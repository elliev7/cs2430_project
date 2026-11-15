"""
profile_step.py -- where does a decode step go? torch.profiler over a few DFlash steps.

  python profile_step.py --dataset speed:throughput_16k --arms hbm,ours:36,ours:0,zerocopy:0 \
      --block-sizes 1,16 --steps 10 --out results/profile_16k.jsonl

Per (arm, block size): warmup, one UNprofiled generate (clean tpot), then TWO profiled
generates: prefill + ~`steps` verify steps, and prefill + 1 step. Decode-only numbers are the
per-kernel difference (greedy decoding is deterministic, so the prefill is identical), divided
by the difference in verify steps. "Command Buffer Full" (CPU stalled on a full launch queue)
is reported separately, not as kernel time. One JSON line per config:
  tpot_ms_clean       unprofiled ms per token (same as run_arms.py measures)
  step_ms_profiled    wall per verify step under the profiler (inflated by profiling)
  gpu_ms_per_step     sum of self device time of all kernels / steps  (GPU busy time)
  gpu_busy_frac       gpu_ms_per_step / step_ms_profiled
  launches_per_step   CUDA kernel launches per step (launch-bound if thousands)
  cuda_malloc, cuda_free, memcpy_async, stream_sync  runtime-API call counts per step
  top_kernels         [(name, ms per step, count per step)] top 12 by self device time
Chrome traces go to results/profile_traces/<arm>_R<R>_b<bs>.json (open in chrome://tracing).
Arm spec: name[:R]  (R = resident layers for ours / zerocopy; default 0).
"""

import argparse
import json
import os
import statistics
import time

import torch

import kvoffload as ko


def parse_arms(spec):
    out = []
    for a in spec.split(","):
        name, _, r = a.partition(":")
        out.append((name, int(r) if r else 0))
    return out


API = ("cudaMalloc", "cudaFree", "cudaMemcpyAsync", "cudaStreamSynchronize", "cudaDeviceSynchronize",
       "cudaLaunchKernel", "cudaStreamWaitEvent", "cudaEventRecord")


def table(prof):
    """key -> [self device us, count, self cpu us] for every profiler key."""
    out = {}
    for e in prof.key_averages():
        out[e.key] = [getattr(e, "self_device_time_total", 0.0) or 0.0, e.count, e.self_cpu_time_total]
    return out


def summarize(full, pre, steps):
    """Decode-only per-step numbers: (full run - prefill-only run) / steps."""
    gpu_us = memcpy_us = cbf_us = 0.0
    launches = 0
    kernels = []
    api = {k: 0 for k in API}
    cpu_us = 0.0
    for n, (dev, cnt, cpu) in full.items():
        d0, c0, cpu0 = pre.get(n, (0.0, 0, 0.0))
        dev, cnt, cpu = dev - d0, cnt - c0, cpu - cpu0
        if n in api:
            api[n] += cnt
        if n.startswith("aten::") or n.startswith("Profiler") or n.startswith("cuda"):
            if n.startswith("aten::"):
                cpu_us += cpu
            continue
        if n == "Command Buffer Full":
            cbf_us += dev
            continue
        if dev <= 0:
            continue
        if n.startswith("Memcpy") or n.startswith("Memset"):
            memcpy_us += dev
        else:
            gpu_us += dev
            launches += cnt
        kernels.append((n[:90], dev / 1e3 / steps, cnt / steps))
    kernels.sort(key=lambda x: -x[1])
    return {
        "gpu_ms_per_step": gpu_us / 1e3 / steps,          # kernels, compute stream mostly
        "memcpy_ms_per_step": memcpy_us / 1e3 / steps,    # copy engine, side stream (overlaps)
        "cmdbuf_full_ms_per_step": cbf_us / 1e3 / steps,  # CPU blocked because the GPU queue was full
        "cpu_aten_ms_per_step": cpu_us / 1e3 / steps,     # CPU-side time inside aten ops (dispatch)
        "launches_per_step": launches / steps,
        **{f"{k}_per_step": v / steps for k, v in api.items()},
        "top_kernels": kernels[:12],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    p.add_argument("--dataset", default="speed:throughput_16k")
    p.add_argument("--prompt-idx", type=int, default=0)
    p.add_argument("--arms", default="hbm,ours:36,ours:0,zerocopy:0")
    p.add_argument("--block-sizes", default="1,16")
    p.add_argument("--steps", type=int, default=10, help="verify steps to profile")
    p.add_argument("--reasoning", default="off")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "dflash_gqa", "dflash_gqa_fold"])
    p.add_argument("--prealloc", action="store_true", help="resident layers use preallocated KV buffers; NOTE: also changes the hbm arm to a preallocated cache")
    p.add_argument("--out", default="results/profile.jsonl")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tiny", action="store_true", help="CPU smoke test with random tiny models")
    args = p.parse_args()

    import dflash.model as dm
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(0)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    if not on_gpu:
        dm._cuda_time = time.perf_counter
    block_sizes = [int(x) for x in args.block_sizes.split(",")]

    if args.tiny:
        import test_kvoffload as tk
        tk.DEVICE = device
        target = tk.tiny_target()
        draft = tk.tiny_drafter(target)
        stops = None
        ids = torch.randint(0, 120, (1, 300), device=device)
    else:
        from dflash.benchmark import apply_chat_template, load_transformers_models, stop_token_ids
        from run_arms import load_prompts
        target, draft, tok = load_transformers_models(args.model, args.draft, device)
        stops = stop_token_ids(target, tok)
        text = load_prompts(args.dataset, args.prompt_idx + 1)[args.prompt_idx]
        chat = apply_chat_template(tok, [{"role": "user", "content": text}], args.reasoning)
        ids = tok.encode(chat, return_tensors="pt", add_special_tokens=False).to(device)
    import gqa_attn
    gqa_attn.use(target, args.attn)
    max_len = ids.shape[1] + 2 * args.steps * max(block_sizes) + 64
    traces = os.path.join(os.path.dirname(args.out) or ".", "profile_traces")
    os.makedirs(traces, exist_ok=True)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if on_gpu else [])

    with open(args.out, "a") as f:
        for arm, r in parse_arms(args.arms):
            knobs = dict(resident_layers=r) if arm in ("ours", "zerocopy") else {}
            if args.prealloc and arm != "hf_offload":
                knobs["prealloc"] = True
            hook = ko.install(target, arm, max_len=max_len, **knobs)
            for bs in block_sizes:
                new_tok = args.steps * (2 if bs > 1 else 1)  # ~steps verify steps at tau~2
                dm.dflash_generate(draft, target, ids[:, :256], 32, None, block_size=bs)  # warmup
                res = dm.dflash_generate(draft, target, ids, new_tok, None, temperature=0.0,
                                         block_size=bs, return_stats=True)
                tpot_clean = 1e3 * res.time_per_output_token
                steps_clean = len(res.acceptance_lengths)
                with profile(activities=acts) as prof:
                    t0 = time.perf_counter()
                    res = dm.dflash_generate(draft, target, ids, new_tok, None, temperature=0.0,
                                             block_size=bs, return_stats=True)
                    wall = time.perf_counter() - t0
                full = table(prof)
                with profile(activities=acts) as prof0:  # prefill + one verify step, same prompt
                    res0 = dm.dflash_generate(draft, target, ids, 1, None, temperature=0.0,
                                              block_size=bs, return_stats=True)
                pre = table(prof0)
                steps = max(1, len(res.acceptance_lengths) - len(res0.acceptance_lengths))
                decode_wall = 1e3 * (res.time_per_output_token * res.num_output_tokens
                                     - res0.time_per_output_token * res0.num_output_tokens)
                row = {
                    "dataset": args.dataset, "arm": arm, "attn": args.attn, "prealloc": args.prealloc, "resident_layers": r, "block_size": bs,
                    "prompt_tokens": res.num_input_tokens, "steps": steps,
                    "mean_accept": statistics.mean(res.acceptance_lengths) if res.acceptance_lengths else 1.0,
                    "tpot_ms_clean": tpot_clean, "steps_clean": steps_clean,
                    "step_ms_profiled": decode_wall / steps,
                    "wall_s_profiled": wall,
                    **summarize(full, pre, steps),
                }
                row["gpu_busy_frac"] = row["gpu_ms_per_step"] / row["step_ms_profiled"] if row["step_ms_profiled"] else None
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{arm:9s} R={r:2d} bs={bs:2d}: tpot {tpot_clean:7.2f} ms clean | step {row['step_ms_profiled']:7.2f} ms "
                      f"profiled, GPU {row['gpu_ms_per_step']:6.2f} ms ({100 * (row['gpu_busy_frac'] or 0):4.1f}% busy), "
                      f"memcpy {row['memcpy_ms_per_step']:5.2f} ms, cmdbuf-full {row['cmdbuf_full_ms_per_step']:5.2f} ms, "
                      f"{row['launches_per_step']:6.0f} launches, malloc {row['cudaMalloc_per_step']:.1f} "
                      f"free {row['cudaFree_per_step']:.1f} sync {row['cudaStreamSynchronize_per_step']:.1f}/step")
                for name, ms, cnt in row["top_kernels"][:6]:
                    print(f"      {ms:7.3f} ms/step  x{cnt:6.1f}  {name}")
                try:
                    prof.export_chrome_trace(os.path.join(traces, f"{arm}_R{r}_b{bs}.json"))
                except Exception as e:  # noqa: BLE001
                    print("  trace export failed:", e)
            ko.free_pool()
    ko.uninstall()


if __name__ == "__main__":
    main()
