"""
linkbench.py -- CPU<->GPU link characterization for KV-shaped transfers.
Runs in ~2 minutes on one GPU and writes results/linkbench_<gpu>.csv.

Measures, with CUDA events on a side stream (the same way kvoffload copies):
  A. H2D / D2H bandwidth vs transfer size, pinned vs pageable host memory
  B. the same while a bf16 GEMM loop runs on the compute stream (overlap and
     interference: does copying slow compute down, and vice versa?)
  C. KV-shaped copies: one layer's prefix for n tokens as ONE contiguous copy
     ([S,B,H,D] host layout, what kvoffload uses) vs H separate per-head
     copies ([B,H,S,D] layout): "many small strided blocks"

Pair with NVIDIA's nvbandwidth for peak numbers if you have time:
  git clone https://github.com/NVIDIA/nvbandwidth && cd nvbandwidth && \
  cmake . && make -j && ./nvbandwidth -t host_to_device_memcpy_ce device_to_host_memcpy_ce
"""

import argparse
import csv
import os

import torch

MB = 1 << 20


def timed_copy(dst, src, stream, iters):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        dst.copy_(src, non_blocking=True)  # warm
        start.record(stream)
        for _ in range(iters):
            dst.copy_(src, non_blocking=True)
        end.record(stream)
    end.synchronize()
    sec = start.elapsed_time(end) / 1e3 / iters
    return src.numel() * src.element_size() / sec / 1e9, sec


class GemmLoad:
    """Keeps the compute stream busy with bf16 GEMMs (HBM- and SM-heavy)."""

    def __init__(self, n=8192):
        self.a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        self.b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        self.flops = 2 * n**3

    def tflops(self, iters=20):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            self.a @ self.b
        e.record()
        e.synchronize()
        return self.flops * iters / (s.elapsed_time(e) / 1e3) / 1e12

    def launch(self, iters):
        for _ in range(iters):
            self.a @ self.b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    p.add_argument("--kv-heads", type=int, default=8)   # Qwen3-8B
    p.add_argument("--head-dim", type=int, default=128)
    args = p.parse_args()
    gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    out = args.out or f"results/linkbench_{gpu}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    side = torch.cuda.Stream()
    rows = []

    sizes = [64 * 1024 * 4**k for k in range(8)] + [512 * MB, 1024 * MB]  # 64 KiB .. 1 GiB
    sizes = sorted(set(s for s in sizes if s <= 1024 * MB))
    load = GemmLoad()
    base_tflops = load.tflops()
    print(f"{gpu}: GEMM alone {base_tflops:.1f} TFLOP/s")

    for pinned in (True, False):
        for size in sizes:
            n = size // 2
            host = torch.empty(n, dtype=torch.bfloat16, pin_memory=pinned)
            dev = torch.empty(n, dtype=torch.bfloat16, device="cuda")
            iters = max(3, min(200, (256 * MB) // size))
            for direction in ("h2d", "d2h"):
                dst, src = (dev, host) if direction == "h2d" else (host, dev)
                bw, _ = timed_copy(dst, src, side, iters)
                # with concurrent GEMMs on the default stream
                torch.cuda.synchronize()
                gs, ge = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                gs.record()
                load.launch(40)
                ge.record()
                bw_busy, _ = timed_copy(dst, src, side, iters)
                ge.synchronize()
                gemm_tflops = load.flops * 40 / (gs.elapsed_time(ge) / 1e3) / 1e12
                rows.append(dict(test="bw", direction=direction, pinned=pinned, bytes=size,
                                 gbps=bw, gbps_under_gemm=bw_busy,
                                 gemm_slowdown=base_tflops / gemm_tflops))
                print(f"{direction} pinned={pinned!s:5} {size / MB:8.2f} MiB  {bw:6.1f} GB/s  "
                      f"(under GEMM {bw_busy:6.1f} GB/s)")
            del host, dev

    # C. KV-shaped: one layer's K for n tokens
    h, d = args.kv_heads, args.head_dim
    for tokens in (256, 1024, 4096, 16384, 32768):
        host_shd = torch.empty(tokens, 1, h, d, dtype=torch.bfloat16, pin_memory=True)
        dev_shd = torch.empty_like(host_shd, device="cuda")
        bw_one, sec_one = timed_copy(dev_shd, host_shd, side, 20)
        host_bhsd = torch.empty(1, h, tokens, d, dtype=torch.bfloat16, pin_memory=True)
        dev_bhsd = torch.empty_like(host_bhsd, device="cuda")
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(side):
            start.record(side)
            for _ in range(20):
                for head in range(h):
                    dev_bhsd[0, head].copy_(host_bhsd[0, head], non_blocking=True)
            end.record(side)
        end.synchronize()
        sec_heads = start.elapsed_time(end) / 1e3 / 20
        nbytes = host_shd.numel() * 2
        rows.append(dict(test="kv_layer", direction="h2d", pinned=True, bytes=nbytes, tokens=tokens,
                         gbps=bw_one, gbps_per_head_copies=nbytes / sec_heads / 1e9))
        print(f"KV layer K, {tokens:6d} tok ({nbytes / MB:6.1f} MiB): one copy {bw_one:6.1f} GB/s, "
              f"{h} per-head copies {nbytes / sec_heads / 1e9:6.1f} GB/s")

    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
