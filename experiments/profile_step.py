"""
profile_step.py -- where does a decode step go? torch.profiler over a few DFlash steps.

  python -m experiments.profile_step --dataset speed:throughput_16k --arms all_gpu,copy_prefetch:36,copy_prefetch:0,zerocopy:0 \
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
  launches_per_step   GPU kernels executed per step (counts kernels inside CUDA graphs too)
  cpu_launch_calls_per_step  host-side launch calls per step: cudaLaunchKernel + cudaGraphLaunch (what the
                      CPU actually pays for; a graph replay is ONE call for ~2000 kernels)
  target_cpu_ms_per_step  host wall inside the target forward during the unprofiled run, no sync (can
                      include waiting on a full launch queue when the GPU is the bottleneck)
  cuda_malloc, cuda_free, memcpy_async, stream_sync  runtime-API call counts per step
  top_kernels         [(name, ms per step, count per step)] top 12 by self device time
Chrome traces go to results/profile_traces/<arm>_R<R>_b<bs>.json (open in chrome://tracing).
Arm spec: name[:R]  (R = resident layers for copy_prefetch / zerocopy; default 0).
"""

import argparse
import json
import os
import statistics
import time

import torch

from kvoffload import cache as ko
from kvoffload.arms import canonical


def parse_arms(spec):
    out = []
    for a in spec.split(","):
        name, _, r = a.partition(":")
        out.append((canonical(name), int(r) if r else 0))
    return out


API = ("cudaMalloc", "cudaFree", "cudaMemcpyAsync", "cudaStreamSynchronize", "cudaDeviceSynchronize",
       "cudaLaunchKernel", "cudaStreamWaitEvent", "cudaEventRecord", "cudaGraphLaunch")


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
        "cpu_launch_calls_per_step": (api["cudaLaunchKernel"] + api["cudaGraphLaunch"]) / steps,
        **{f"{k}_per_step": v / steps for k, v in api.items()},
        "top_kernels": kernels[:12],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    p.add_argument("--dataset", default="speed:throughput_16k")
    p.add_argument("--prompt-idx", type=int, default=0)
    p.add_argument("--arms", default="all_gpu,copy_prefetch:36,copy_prefetch:0,zerocopy:0")
    p.add_argument("--block-sizes", default="1,16")
    p.add_argument("--steps", type=int, default=10, help="verify steps to profile")
    p.add_argument("--reasoning", default="off")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "dflash_gqa", "dflash_gqa_fold"])
    p.add_argument("--prealloc", action="store_true", help="resident layers use preallocated KV buffers; NOTE: also changes the hbm arm to a preallocated cache")
    p.add_argument("--compile", nargs="?", const="default", default=None, metavar="MODE",
                   help="torch.compile the target's decoder layers (step_opt.py): fuses RMSNorm/rotary/MLP elementwise "
                   "ops. MODE = default (if given bare) or e.g. max-autotune-no-cudagraphs. Off by default. WARNING: compiled "
                   "numerics differ from eager (bf16 fusion), so generated tokens change vs the stock run")
    p.add_argument("--cuda-graph", action="store_true",
                   help="replay the target forward as CUDA graphs per (q_len, 256-token KV bucket) (step_opt.GraphTarget). "
                   "Needs --attn dflash_gqa_fold --prealloc; arms all_gpu, copy_prefetch with all layers resident, zerocopy. copy_prefetch/copy_ondemand with "
                   "offloaded layers and split attention RAISE under this flag. Off by default")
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
        from kvoffload import tiny as tk
        tk.DEVICE = device
        target = tk.tiny_target()
        draft = tk.tiny_drafter(target)
        stops = None
        ids = torch.randint(0, 120, (1, 300), device=device)
    else:
        from dflash.benchmark import apply_chat_template, load_transformers_models, stop_token_ids
        from experiments.run_arms import load_prompts
        target, draft, tok = load_transformers_models(args.model, args.draft, device)
        stops = stop_token_ids(target, tok)
        text = load_prompts(args.dataset, args.prompt_idx + 1)[args.prompt_idx]
        chat = apply_chat_template(tok, [{"role": "user", "content": text}], args.reasoning)
        ids = tok.encode(chat, return_tensors="pt", add_special_tokens=False).to(device)
    from kvoffload import gqa_attn
    gqa_attn.use(target, args.attn)
    graph = None
    if args.cuda_graph:
        from kvoffload import step_opt
        graph = step_opt.GraphTarget(target)  # before the timer wrap: replays are timed as one forward
    host_ms = []  # host wall of each target forward (prefill first), no synchronization
    fwd = target.forward

    def timed_forward(*a, **k):
        t0 = time.perf_counter()
        out = fwd(*a, **k)
        host_ms.append(1e3 * (time.perf_counter() - t0))
        return out

    target.forward = timed_forward
    if args.compile:
        from kvoffload import step_opt
        step_opt.compile_target(target, args.compile)
    max_len = ids.shape[1] + 2 * args.steps * max(block_sizes) + 64
    traces = os.path.join(os.path.dirname(args.out) or ".", "profile_traces")
    os.makedirs(traces, exist_ok=True)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if on_gpu else [])

    with open(args.out, "a") as f:
        for arm, r in parse_arms(args.arms):
            knobs = dict(resident_layers=r) if arm in ("copy_prefetch", "zerocopy") else {}
            if args.prealloc and arm != "hf_roundtrip_copy":
                knobs["prealloc"] = True
            hook = ko.install(target, arm, max_len=max_len, **knobs)
            if graph:
                graph.attach(block_sizes, all_sizes=True)  # every q_len 1..bs gets a graph: no eager fallback in the profiled steps
            for bs in block_sizes:
                new_tok = args.steps * (2 if bs > 1 else 1)  # ~steps verify steps at tau~2
                dm.dflash_generate(draft, target, ids[:, :256], 32, None, block_size=bs)  # warmup
                if graph:  # untimed pass: captures the graphs (lazy) so the timed runs only replay
                    dm.dflash_generate(draft, target, ids, new_tok, None, temperature=0.0, block_size=bs)
                host_ms.clear()
                if graph:
                    graph.replays = graph.eager_decode = 0
                res = dm.dflash_generate(draft, target, ids, new_tok, None, temperature=0.0,
                                         block_size=bs, return_stats=True)
                g_replays = graph.replays if graph else 0
                g_share = g_replays / max(1, g_replays + graph.eager_decode) if graph else None
                cpu_fwd = statistics.mean(host_ms[1:]) if len(host_ms) > 1 else None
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
                    "dataset": args.dataset, "arm": arm, "attn": args.attn, "prealloc": args.prealloc, "compile": args.compile, "cuda_graph": args.cuda_graph, "resident_layers": r, "block_size": bs,
                    "prompt_tokens": res.num_input_tokens, "steps": steps,
                    "mean_accept": statistics.mean(res.acceptance_lengths) if res.acceptance_lengths else 1.0,
                    "tpot_ms_clean": tpot_clean, "target_cpu_ms_per_step": cpu_fwd, "steps_clean": steps_clean,
                    "graph_replays": g_replays, "graph_step_share": g_share,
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
                      f"{row['launches_per_step']:6.0f} kernels/{row['cpu_launch_calls_per_step']:.0f} host launch calls, "
                      f"target fwd host {cpu_fwd or 0:.1f} ms, malloc {row['cudaMalloc_per_step']:.1f} "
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
