"""
sm_read_bench.py -- can SMs read host memory in place at link speed? (the DirectKV premise)

  python -m experiments.sm_read_bench            # writes results/sm_read_<gpu>.csv, ~2 min

Measures with CUDA events on one GPU:
  dma_h2d     copy engine, pinned host -> HBM (what the `copy_prefetch` arm does)             -> beta_dma
  sm_read     a kernel reading a GPU-mapped host buffer (hostmem.read_reduce), vs #blocks -> beta_sm
  sm_write    SM writes into mapped host memory (zerocopy's tail append / prefill store)
  sdpa        torch SDPA (the op the zerocopy arm runs) with K/V in HBM vs in mapped host memory,
              q_len 1 (enable_gqa, flash) and 16 (repeat_kv + causal mask, as transformers does
              for a verify block), at 8k/16k/32k context, Qwen3-8B geometry (8 kv heads x 128).
              Effective GB/s = K+V bytes / time.
"""

import argparse
import csv
import os

import torch
import torch.nn.functional as F

from kvoffload import hostmem

MB = 1 << 20


def ev_time(fn, iters, stream=None):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ctx = torch.cuda.stream(stream) if stream is not None else torch.no_grad()
    with ctx:
        fn()
        torch.cuda.synchronize()
        s.record(stream)
        for _ in range(iters):
            fn()
        e.record(stream)
    e.synchronize()
    return s.elapsed_time(e) / 1e3 / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    args = p.parse_args()
    gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    out = args.out or f"results/sm_read_{gpu}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    rows = []
    hostmem.selftest()

    n = 1 << 30  # 1 GiB
    host = hostmem.host_tensor((n // 2,), torch.bfloat16)
    print("pointer attrs:", hostmem.pointer_attrs(host.data_ptr()))
    host.cpu_view.fill_(1.0)
    dev = torch.empty_like(host, device="cuda")
    side = torch.cuda.Stream()

    sec = ev_time(lambda: dev.copy_(host.cpu_view, non_blocking=True), 10, side)
    rows.append(dict(test="dma_h2d", bytes=n, blocks=0, gbps=n / sec / 1e9))
    print(f"dma_h2d   1 GiB: {n / sec / 1e9:7.1f} GB/s")

    for blocks in (16, 64, 132, 264, 528, 1056):
        bpb = n // blocks // 16 * 16
        sec = ev_time(lambda: hostmem.read_reduce(host, blocks, 256, bpb, False), 5)
        rows.append(dict(test="sm_read", bytes=bpb * blocks, blocks=blocks, gbps=bpb * blocks / sec / 1e9))
        print(f"sm_read   {blocks:5d} blocks x 256 thr: {bpb * blocks / sec / 1e9:7.1f} GB/s")
    # HBM reference for the same kernel
    for blocks in (132, 1056):
        bpb = n // blocks // 16 * 16
        sec = ev_time(lambda: hostmem.read_reduce(dev, blocks, 256, bpb, False), 5)
        rows.append(dict(test="sm_read_hbm", bytes=bpb * blocks, blocks=blocks, gbps=bpb * blocks / sec / 1e9))
        print(f"sm_read   {blocks:5d} blocks from HBM: {bpb * blocks / sec / 1e9:7.1f} GB/s")
    sec = ev_time(lambda: host.copy_(dev), 5)  # SM copy kernel writing to host
    rows.append(dict(test="sm_write", bytes=n, blocks=0, gbps=n / sec / 1e9))
    print(f"sm_write  1 GiB (copy_ kernel HBM->host): {n / sec / 1e9:7.1f} GB/s")
    del host, dev
    torch.cuda.empty_cache()

    H, Hq, D = 8, 32, 128
    for S in (8192, 16384, 32768):
        kv_bytes = 2 * S * H * D * 2
        q1 = torch.randn(1, Hq, 1, D, device="cuda", dtype=torch.bfloat16)
        q16 = torch.randn(1, Hq, 16, D, device="cuda", dtype=torch.bfloat16)
        for place in ("hbm", "host"):
            if place == "hbm":
                kh = torch.randn(S, 1, H, D, device="cuda", dtype=torch.bfloat16)
                vh = torch.randn(S, 1, H, D, device="cuda", dtype=torch.bfloat16)
            else:
                kh = hostmem.host_tensor((S, 1, H, D), torch.bfloat16)
                vh = hostmem.host_tensor((S, 1, H, D), torch.bfloat16)
                kh.cpu_view.normal_()
                vh.cpu_view.normal_()
            k, v = kh.permute(1, 2, 0, 3), vh.permute(1, 2, 0, 3)  # [B,H,S,D] view, as the arms return
            # q_len 1: GQA inside the kernel (transformers uses enable_gqa when there is no mask)
            sec = ev_time(lambda: F.scaled_dot_product_attention(q1, k, v, enable_gqa=True), 20)
            rows.append(dict(test="sdpa_q1", bytes=kv_bytes, blocks=S, place=place, ms=sec * 1e3, gbps=kv_bytes / sec / 1e9))
            print(f"sdpa q=1  S={S:6d} {place:4s}: {sec * 1e3:7.3f} ms  {kv_bytes / sec / 1e9:7.1f} GB/s effective")
            # q_len 16 with a causal mask: transformers expands KV (repeat_kv) then calls SDPA
            mask = torch.ones(16, S, dtype=torch.bool, device="cuda").tril(diagonal=S - 16)[None, None]

            def verify():
                kk = k[:, :, None].expand(1, H, Hq // H, S, D).reshape(1, Hq, S, D)
                vv = v[:, :, None].expand(1, H, Hq // H, S, D).reshape(1, Hq, S, D)
                return F.scaled_dot_product_attention(q16, kk, vv, attn_mask=mask)
            sec = ev_time(verify, 10)
            rows.append(dict(test="sdpa_q16_repeatkv", bytes=kv_bytes, blocks=S, place=place, ms=sec * 1e3, gbps=kv_bytes / sec / 1e9))
            print(f"sdpa q=16 S={S:6d} {place:4s} (repeat_kv+mask): {sec * 1e3:7.3f} ms  {kv_bytes / sec / 1e9:7.1f} GB/s effective")
            sec = ev_time(lambda: F.scaled_dot_product_attention(q16, k, v, enable_gqa=True, is_causal=False), 10)
            rows.append(dict(test="sdpa_q16_gqa", bytes=kv_bytes, blocks=S, place=place, ms=sec * 1e3, gbps=kv_bytes / sec / 1e9))
            print(f"sdpa q=16 S={S:6d} {place:4s} (enable_gqa, no mask): {sec * 1e3:7.3f} ms  {kv_bytes / sec / 1e9:7.1f} GB/s effective")
            del kh, vh, k, v
            torch.cuda.empty_cache()

    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
