"""
bench_kv_host_attn.py -- GPU only. KV-stationary kernel vs SDPA (repeat_kv + causal mask, what transformers
does for a verify block), K/V in HBM and in GPU-mapped pinned host memory, at 8k/16k/32k, one layer.
Effective GB/s = K+V bytes / median time. Appends to results/kernel_bench_stats.csv.
"""

import csv
import os

import torch

from kvoffload import hostmem
from kvoffload.kv_host_attn import kv_host_attn
from kvoffload.kv_host_attn_ref import sdpa_ref

HQ, HKV, D, Q = 32, 8, 128, 16


def ev_time(fn, iters=20, warm=10):
    """Per-iteration ms stats. A single 40-75 ms launch-side stall appears at a random S once pinned mapped host
    memory exists in the process; it must stay visible, so report median, mean, max and the count of iterations
    above 5x the median instead of one number."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    for i in range(iters):
        evs[i].record()
        fn()
    evs[iters].record()
    torch.cuda.synchronize()
    ts = sorted(evs[i].elapsed_time(evs[i + 1]) for i in range(iters))
    med = ts[iters // 2]
    return dict(ms=med, mean_ms=sum(ts) / iters, max_ms=ts[-1], n_over_5x=sum(t > 5 * med for t in ts))


def sdpa_transformers_like(q, k, v, mask):
    kk = k.permute(1, 2, 0, 3).repeat_interleave(HQ // HKV, dim=1)  # repeat_kv: reads (and expands) K/V
    vv = v.permute(1, 2, 0, 3).repeat_interleave(HQ // HKV, dim=1)
    return torch.nn.functional.scaled_dot_product_attention(q, kk, vv, attn_mask=mask)


def sdpa_gqa_nomask(q, k, v):
    # the path every arm takes after T1: enable_gqa, no mask (timing only; not causal for Q=16)
    return torch.nn.functional.scaled_dot_product_attention(
        q, k.permute(1, 2, 0, 3), v.permute(1, 2, 0, 3), enable_gqa=True)


def main():
    os.makedirs("results", exist_ok=True)
    rows = []
    dt = torch.bfloat16
    for S in (8192, 16384, 32768):
        q = torch.randn(1, HQ, Q, D, device="cuda", dtype=dt)
        kh, vh = torch.randn(S, 1, HKV, D, device="cuda", dtype=dt), torch.randn(S, 1, HKV, D, device="cuda", dtype=dt)
        kx, vx = hostmem.host_tensor((S, 1, HKV, D), dt), hostmem.host_tensor((S, 1, HKV, D), dt)
        kx.cpu_view.copy_(kh.cpu()), vx.cpu_view.copy_(vh.cpu())
        mask = (torch.arange(S, device="cuda")[None, :] <= (S - Q + torch.arange(Q, device="cuda"))[:, None])  # built once
        nbytes = 2 * S * HKV * D * 2
        ref = sdpa_ref(q.float().cpu(), kh.float().cpu(), vh.float().cpu())
        for place, k, v in (("hbm", kh, vh), ("host", kx, vx)):
            err = (kv_host_attn(q, k, v).float().cpu() - ref).abs().max().item()
            for name, fn in (("kernel", lambda: kv_host_attn(q, k, v)), ("sdpa_repeat_kv_mask", lambda: sdpa_transformers_like(q, k, v, mask)),
                             ("sdpa_gqa_nomask", lambda: sdpa_gqa_nomask(q, k, v))):
                st = ev_time(fn)
                rows.append(dict(S=S, place=place, impl=name, ms=round(st["ms"], 3), mean_ms=round(st["mean_ms"], 3),
                                 max_ms=round(st["max_ms"], 3), n_over_5x=st["n_over_5x"],
                                 gbps=round(nbytes / st["ms"] / 1e6, 1), kernel_err=f"{err:.1e}"))
                print(rows[-1], flush=True)
    new = not os.path.exists("results/kernel_bench_stats.csv")
    with open("results/kernel_bench_stats.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
