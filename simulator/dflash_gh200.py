"""Build batch-one replay inputs and evaluate predictions using archived GH200 data."""
import argparse
import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from kvoffload.arms import canonical

from .dflash_sim import TARGET, integer, replay, time_batch

ARCHIVE = Path(__file__).resolve().parents[1] / "results/gh200"
TRAIN_IDS = {0, 1, 2}
BYTES_PER_LAYER_TOKEN = TARGET.kv_bytes_per_token // TARGET.layers


def read_rows(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{**r, "arm": canonical(r["arm"])} if "arm" in r else r for r in rows]


def observed_step(row):
    return row["tpot_ms"] * row["output_tokens"] / row["verify_steps"]


@dataclass(frozen=True)
class Profile:
    draft_ms: float
    layers_ms: list[float]
    bandwidth_gbps: float
    per_copied_layer_ms: float

    def round_input(self, context_tokens, resident_layers, tail_tokens):
        integer(context_tokens, "context_tokens")
        integer(resident_layers, "resident_layers")
        integer(tail_tokens, "tail_tokens")
        if resident_layers > TARGET.layers:
            raise ValueError("resident_layers exceeds target layers")
        size = max(0, context_tokens - tail_tokens) * BYTES_PER_LAYER_TOKEN
        copies = [0] * resident_layers + [size] * (TARGET.layers - resident_layers)
        durations = [t + (self.per_copied_layer_ms if n else 0) for t, n in zip(self.layers_ms, copies)]
        return dict(draft_ms=self.draft_ms, verify_layer_ms=durations, copy_bytes=copies)


def fit(context_k, block, runs):
    # The all-resident preallocated arm defines wall time. Use a second instrumented
    # run only for relative layer weights and an inferred out-of-layer time fraction.
    train = [r for r in runs if r["arm"] == "copy_prefetch" and r["resident_layers"] == TARGET.layers
             and r["block_size"] == block and r["prompt_idx"] in TRAIN_IDS]
    base = statistics.median(observed_step(r) for r in train)
    rows = read_rows(ARCHIVE / f"layer_times_{context_k}k.jsonl")
    weights = []
    residuals = []
    for train_row in train:
        group = sorted((r for r in rows if r["block_size"] == block
                        and r["prompt_idx"] == train_row["prompt_idx"]), key=lambda r: r["layer"])
        if ([r["layer"] for r in group] != list(range(TARGET.layers))
                or any(r["prompt_tokens"] != train_row["prompt_tokens"] for r in group)):
            raise ValueError("incomplete or mismatched GH200 layer profile")
        total = sum(r["c_layer_ms"] for r in group)
        weights.append([r["c_layer_ms"] / total for r in group])
        residuals.append(1 - total / group[0]["step_ms"])
    # The residual also includes sampling and the LM head. Its assignment to
    # the draft interval is an overlap assumption, not an isolated draft measurement.
    draft = base * statistics.mean(residuals) if block > 1 else 0.0
    layers = [(base - draft) * statistics.mean(values) for values in zip(*weights)]
    with (ARCHIVE / "linkbench_NVIDIA_GH200_480GB.csv").open() as f:
        bw = next(float(r["gbps"]) for r in csv.DictReader(f)
                  if r["test"] == "bw" and r["direction"] == "h2d" and r["pinned"] == "True"
                  and int(r["bytes"]) == 64 * 1024**2)
    # The eager implementation also constructs offloaded views, submits copies,
    # and appends the local tail. Fit their combined wall-time penalty separately
    # from the modeled DMA wait, using only the same training prompts at R=18.
    provisional = Profile(draft, layers, bw, 0)
    penalties = []
    for r in runs:
        if (r["arm"] == "copy_prefetch" and r["resident_layers"] == 18 and r["block_size"] == block
                and r["prompt_idx"] in TRAIN_IDS):
            t = provisional.round_input(r["prompt_tokens"] + r["output_tokens"] // 2, 18,
                                        r["tail_keep"] + r["flush_chunk"] // 2)
            baseline = time_batch(draft, layers, t["copy_bytes"], bw, r["num_slots"])
            penalties.append((observed_step(r) - baseline.elapsed_ms) / (TARGET.layers - 18))
    return Profile(draft, layers, bw, max(0.0, statistics.median(penalties)))


def validate():
    report = []
    for context in (8, 16):
        rows = read_rows(ARCHIVE / f"sweep_{context}k.jsonl")
        for block in (1, 16):
            profile = fit(context, block, rows)
            for resident in sorted({r["resident_layers"] for r in rows if r["arm"] == "copy_prefetch"}):
                errors = []
                byte_errors = []
                predictions = []
                observed = []
                for r in rows:
                    if (r["arm"] != "copy_prefetch" or r["prompt_idx"] in TRAIN_IDS
                            or r["resident_layers"] != resident or r["block_size"] != block):
                        continue
                    # Approximate the mean committed context and the unflushed chunk.
                    ctx = r["prompt_tokens"] + r["output_tokens"] // 2
                    t = profile.round_input(ctx, resident, r["tail_keep"] + r["flush_chunk"] // 2)
                    pred = time_batch(t["draft_ms"], t["verify_layer_ms"], t["copy_bytes"],
                                      profile.bandwidth_gbps, r["num_slots"])
                    measured = observed_step(r)
                    predictions.append(pred.elapsed_ms)
                    observed.append(measured)
                    errors.append(abs(pred.elapsed_ms / measured - 1))
                    if r["h2d_mb_per_step"] > 0:
                        byte_errors.append(abs(pred.h2d_bytes / (r["h2d_mb_per_step"] * 1e6) - 1))
                report.append(dict(context_k=context, block_size=block, resident_layers=resident,
                                   held_out_cases=len(errors), simulated_ms=statistics.mean(predictions),
                                   observed_ms=statistics.mean(observed), step_mape_pct=100*statistics.mean(errors),
                                   h2d_mape_pct=100*statistics.mean(byte_errors) if byte_errors else None))
    return report


def make_trace(args):
    data = args.request.read_text()
    try:
        records = [json.loads(data)]
    except json.JSONDecodeError:
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
    matches = [r for r in records if args.id is None or r["id"] == args.id]
    if len(matches) != 1:
        raise ValueError("select exactly one request with --id")
    row = matches[0]
    runs = read_rows(ARCHIVE / f"sweep_{args.context_k}k.jsonl")
    profile = fit(args.context_k, args.block_size, runs)
    if "block_size" in row and row["block_size"] != args.block_size:
        raise ValueError("request acceptance trace comes from a different block size")
    integer(row["prompt_tokens"], "prompt_tokens", 1)
    integer(row["output_limit"], "output_limit", 1)
    integer(args.resident_layers, "resident_layers")
    if args.resident_layers > TARGET.layers:
        raise ValueError("resident_layers exceeds target layers")
    if args.resident_layers not in {r["resident_layers"] for r in runs if r["arm"] == "copy_prefetch"}:
        raise ValueError("choose a resident-layer count from the measured sweep")
    ctx = row["prompt_tokens"]
    timings = []
    host = max(0, ctx - args.tail_tokens)
    for produced in row["acceptance_lengths"]:
        eligible = ctx - args.tail_tokens - host
        if eligible >= 64:
            host += eligible
        timing = profile.round_input(ctx, args.resident_layers, ctx - host)
        timings.append(timing)
        ctx += produced
    cfg = dict(source=f"GH200 {args.context_k}k batch-one estimate with inferred stage split. "
                      + str(row["source"]), block_size=args.block_size, slots=2,
               bandwidth_gbps=profile.bandwidth_gbps, requests=[row], round_timings=timings)
    replay(cfg)  # Validate the trace before exporting it.
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    trace = sub.add_parser("trace", help="export a batch-one trace for dflash_sim")
    trace.add_argument("request", type=Path)
    trace.add_argument("--id", help="select one request from a captured JSONL file")
    trace.add_argument("--context-k", type=int, choices=(8, 16), required=True)
    trace.add_argument("--block-size", type=int, choices=(1, 16), required=True)
    trace.add_argument("--resident-layers", type=int, default=36)
    trace.add_argument("--tail-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.cmd == "trace":
        integer(args.tail_tokens, "tail_tokens")
    print(json.dumps(validate() if args.cmd == "validate" else make_trace(args), indent=2))


if __name__ == "__main__":
    main()
