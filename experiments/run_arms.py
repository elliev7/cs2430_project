"""
run_arms.py -- the evaluation sweep. One JSON line per (prompt, arm, knobs, block size).

Examples
  # baseline reproduction (HBM only): autoregressive (block 1) vs DFlash (block 16)
  python -m experiments.run_arms --dataset gsm8k --max-samples 16 --arms all_gpu --block-sizes 1,16 \
      --max-new-tokens 512 --out results/repro_gsm8k.jsonl

  # four arms at a long context, AR and speculative
  python -m experiments.run_arms --dataset speed:throughput_8k --max-samples 8 \
      --arms all_gpu,hf_roundtrip_copy,copy_on_demand,copy_prefetch --block-sizes 1,16 --out results/arms_8k.jsonl

  # offload-fraction sweep for the break-even plot (R = layers kept in HBM)
  python -m experiments.run_arms --dataset speed:throughput_16k --max-samples 6 --arms copy_prefetch \
      --resident-layers 0,9,18,27 --block-sizes 1,16 --out results/sweep_16k.jsonl

  # the four placements of the report's placement figure at the same R, in one run
  # (num_slots 2,3: unless 1/f is a whole number, interleaving needs a third buffer to reach its bound)
  python -m experiments.run_arms --dataset speed:throughput_16k --max-samples 6 --arms all_gpu,copy_prefetch \
      --resident-mode first,interleaved,rotate_writeback,rotate_fullcopy --resident-layers 9,18,27 \
      --num-slots 2,3 --block-sizes 1,16 --out results/placement_16k.jsonl
"""

import argparse
import hashlib
import json
import os
import statistics
import time

import torch

from kvoffload import cache as ko
from kvoffload.arms import canonical

SPEED_MASK = "FULL BENCHMARK DATA SHOULD BE FETCHED"


def load_prompts(name, n):
    """`speed:<config>` loads nvidia/SPEED-Bench (e.g. speed:throughput_8k,
    speed:qualitative); anything else goes to DFlash's own dataset loader."""
    if name.startswith("speed:"):
        from datasets import load_dataset

        ds = load_dataset("nvidia/SPEED-Bench", name=name.split(":", 1)[1], split="test")
        ds = ds.shuffle(seed=0, keep_in_memory=True)
        rows = []
        for row in ds:
            turns = row.get("turns") or []
            if not turns or SPEED_MASK in turns[0]:
                continue  # masked rows need NVIDIA's specdec_bench fetcher
            rows.append(turns[0])
            if len(rows) >= n:
                break
        if not rows:
            raise SystemExit(f"no unmasked rows in {name}; fetch the full data with specdec_bench")
        return rows
    from dflash.benchmark import load_and_process_dataset

    return [x["turns"][0] for x in load_and_process_dataset(name)[:n]]


def arm_grid(args):
    grid = []
    modes = args.resident_mode.split(",")
    for arm in map(canonical, args.arms.split(",")):
        if arm == "copy_prefetch":
            for mode in modes:
                for r in [int(x) for x in args.resident_layers.split(",")]:
                    for s in [int(x) for x in args.num_slots.split(",")]:
                        for phase in [int(x) for x in args.phase_prefetch.split(",")]:
                            grid.append((arm, dict(resident_layers=r, num_slots=s, phase_prefetch=bool(phase),
                                                   tail_keep=args.tail_keep, flush_chunk=args.flush_chunk,
                                                   resident_mode=mode)))
        elif arm == "zerocopy":
            for mode in modes:
                for r in [int(x) for x in args.resident_layers.split(",")]:
                    for split in [int(x) for x in args.zc_split.split(",")]:
                        grid.append((arm, dict(resident_layers=r, tail_keep=args.tail_keep,
                                               flush_chunk=args.flush_chunk, resident_mode=mode,
                                               split_attn=bool(split))))
        elif arm == "copy_on_demand":
            grid.append((arm, dict(tail_keep=args.tail_keep, flush_chunk=args.flush_chunk)))
        else:
            grid.append((arm, {}))
    return grid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--max-samples", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-sizes", default="16", help="1 = autoregressive baseline")
    p.add_argument("--arms", default="all_gpu,hf_roundtrip_copy,copy_on_demand,copy_prefetch")
    p.add_argument("--resident-layers", default="0")
    p.add_argument("--resident-mode", default="first",
                   help="placement of the R layers kept in HBM: first | last | interleaved (copy_prefetch and "
                   "zerocopy), rotate_fullcopy | rotate_writeback (copy_prefetch only; R layers held plus "
                   "--num-slots spare buffers), or a comma list to compare them in one run")
    p.add_argument("--num-slots", default="2")
    p.add_argument("--phase-prefetch", default="1", help="'1', '0', or '0,1' to ablate")
    p.add_argument("--zc-split", default="0", help="zerocopy: '1' = host prefix + HBM tail split attention "
                   "(makes --tail-keep meaningful), '0', or '0,1' to compare")
    p.add_argument("--tail-keep", type=int, default=64)
    p.add_argument("--flush-chunk", type=int, default=64)
    p.add_argument("--reasoning", default="off", help="Qwen3-*-DFlash-b16 drafters are non-thinking")
    p.add_argument("--max-prompt-tokens", type=int, default=None, help="truncate long prompts (left)")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "dflash_gqa", "dflash_gqa_fold"],
                   help="target attention: stock sdpa (default) or the repeat_kv-free variants in gqa_attn.py")
    p.add_argument("--prealloc", action="store_true",
                   help="resident layers use fixed preallocated KV buffers instead of torch.cat; NOTE: this also changes the hbm reference arm to a preallocated cache")
    p.add_argument("--compile", nargs="?", const="default", default=None, metavar="MODE",
                   help="torch.compile the target's decoder layers (step_opt.py): fuses RMSNorm/rotary/MLP elementwise "
                   "ops. MODE = default (if given bare) or e.g. max-autotune-no-cudagraphs. Off by default. WARNING: compiled "
                   "numerics differ from eager (bf16 fusion), so generated tokens change vs the stock run (8k: different text); "
                   "compare only against another run with the same --compile. Measured 8k, 1 prompt: first differing generated token is #2 (index 7918 of 8035 incl. 7916 prompt tokens); inductor emulate_precision_casts=True does not restore the stock hash")
    p.add_argument("--cuda-graph", action="store_true",
                   help="replay the target forward as CUDA graphs per (q_len, 256-token KV bucket) (step_opt.GraphTarget). "
                   "Needs --attn dflash_gqa_fold --prealloc; arms all_gpu, copy_prefetch with all layers resident, zerocopy. copy_prefetch/copy_on_demand with "
                   "offloaded layers and --zc-split 1 (split attention) RAISE under this flag. Off by default")
    p.add_argument("--out", default="results/run.jsonl")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    modes = args.resident_mode.split(",")
    unknown = [m for m in modes if m not in ko.RESIDENT_MODES]
    if unknown:
        p.error(f"--resident-mode {','.join(unknown)}: choose from {', '.join(ko.RESIDENT_MODES)}")
    if any(m in ko.ROTATE_MODES for m in modes) and "zerocopy" in map(canonical, args.arms.split(",")):
        p.error("rotation modes need staged copying: run zerocopy in a separate invocation without them")

    from dflash.benchmark import apply_chat_template, load_transformers_models, stop_token_ids
    import dflash.model as dm

    torch.manual_seed(0)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    if not on_gpu:
        dm._cuda_time = time.perf_counter  # smoke tests only; numbers are meaningless on CPU
    target, draft, tok = load_transformers_models(args.model, args.draft, device)
    stops = stop_token_ids(target, tok)
    from kvoffload import gqa_attn
    gqa_attn.use(target, args.attn)
    if args.compile:
        from kvoffload import step_opt
        step_opt.compile_target(target, args.compile)
    graph = None
    if args.cuda_graph:
        from kvoffload import step_opt
        graph = step_opt.GraphTarget(target)
    block_sizes = [int(x) for x in args.block_sizes.split(",")]

    prompts = []
    for text in load_prompts(args.dataset, args.max_samples):
        chat = apply_chat_template(tok, [{"role": "user", "content": text}], args.reasoning)
        ids = tok.encode(chat, return_tensors="pt", add_special_tokens=False)
        if args.max_prompt_tokens and ids.shape[1] > args.max_prompt_tokens:
            ids = ids[:, -args.max_prompt_tokens:]
        prompts.append(ids.to(device))
    max_len = max(x.shape[1] for x in prompts) + args.max_new_tokens + max(block_sizes) + 32
    per_tok = ko.kv_bytes_per_token(target.config, target.dtype)
    print(f"{len(prompts)} prompts, lengths {min(x.shape[1] for x in prompts)}-"
          f"{max(x.shape[1] for x in prompts)}, max_len={max_len}, "
          f"target KV {per_tok / 1024:.0f} KiB/token -> {per_tok * max_len / 2**30:.2f} GiB at max_len")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    reference = {}  # (prompt idx, block size) -> hash of HBM output
    with open(args.out, "a") as f:
        for arm, knobs in arm_grid(args):
            if args.prealloc and arm in ("all_gpu", "copy_on_demand", "copy_prefetch", "zerocopy"):
                knobs = {**knobs, "prealloc": True}
            hook = ko.install(target, arm, max_len=max_len, **knobs)
            if graph:
                graph.attach(block_sizes)
            for bs in block_sizes:
                # warmup: kernels, allocator, pinned pool
                dm.dflash_generate(draft, target, prompts[0][:, :256], 32, None, block_size=bs)
                for i, ids in enumerate(prompts):
                    if graph:  # untimed pass: captures this prompt's graphs (lazy) so the timed run only replays
                        dm.dflash_generate(draft, target, ids, args.max_new_tokens, stops, temperature=0.0, block_size=bs)
                    hook.stats.reset()
                    if graph:
                        graph.replays = graph.eager_decode = 0
                    if on_gpu:
                        torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    res = dm.dflash_generate(draft, target, ids, args.max_new_tokens, stops,
                                             temperature=0.0, block_size=bs, return_stats=True)
                    wall = time.perf_counter() - t0
                    out_hash = hashlib.sha1(res.output_ids.cpu().numpy().tobytes()).hexdigest()[:12]
                    if arm == "all_gpu":
                        reference[(i, bs)] = out_hash
                    steps = max(1, len(res.acceptance_lengths))
                    row = {
                        "dataset": args.dataset, "prompt_idx": i, "prompt_tokens": res.num_input_tokens,
                        "arm": arm, **knobs, "attn": args.attn, "compile": args.compile, "cuda_graph": args.cuda_graph, "block_size": bs,
                        "output_tokens": res.num_output_tokens,
                        "ttft_s": res.time_to_first_token,
                        "tpot_ms": 1e3 * res.time_per_output_token,
                        "tok_per_s": 1.0 / res.time_per_output_token,
                        "mean_accept": statistics.mean(res.acceptance_lengths) if res.acceptance_lengths else None,
                        "verify_steps": len(res.acceptance_lengths),
                        "wall_s": wall,
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if on_gpu else 0.0,
                        "h2d_mb_per_step": hook.stats.h2d_bytes / 1e6 / steps,
                        "d2h_mb_per_step": hook.stats.d2h_bytes / 1e6 / steps,
                        "suppressed_mb_total": hook.stats.suppressed_bytes / 1e6,
                        "zc_read_mb_per_step": hook.stats.zc_read_bytes / 1e6 / steps,
                        "swaps_per_step": hook.stats.swaps / steps,
                        "writeback_mb_per_step": hook.stats.writeback_bytes / 1e6 / steps,
                        "kv_bytes_per_token": per_tok,
                        "graph_replays": graph.replays if graph else 0,
                        "graph_step_share": graph.replays / max(1, graph.replays + graph.eager_decode) if graph else None,
                        "out_hash": out_hash,
                        "matches_hbm": reference.get((i, bs)) == out_hash if (i, bs) in reference else None,
                    }
                    if isinstance(hook.last_cache, ko.OffloadedKVCache):
                        row.update(hook.last_cache.footprint())
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"{arm:10s} {json.dumps(knobs):70s} bs={bs:2d} p{i} "
                          f"ctx={row['prompt_tokens']:6d} {row['tok_per_s']:7.1f} tok/s "
                          f"acc={row['mean_accept'] or 0:.2f} h2d/step={row['h2d_mb_per_step']:8.1f}MB "
                          f"peak={row['peak_gpu_gib']:.1f}GiB match={row['matches_hbm']}")
            ko.free_pool()
    ko.uninstall()


if __name__ == "__main__":
    main()
