"""fig_placement.py -- overhead of the four placements against the offloaded fraction. No GPU.

  python -m analysis.fig_placement --out /tmp/placement                    # the report's L40S rows
  python -m analysis.fig_placement --runs "results/placement_demo_*.jsonl" --out /tmp/demo --watch 10

Reads run_arms.py rows that hold copy_prefetch runs with a --resident-mode and the all_gpu runs
of the same process. Overhead is a run's time per token divided by the all_gpu time per token
for the same prompt and block size in the same file. Writes fig_placement_results.pdf / .png
to --out and prints the mean overhead per placement, offloaded fraction and mode.

--runs takes files or globs. When a configuration appears in several files, the file given
last is used. The default is the selection that results/l40s/placement_16k/README.md lists.
--watch N redraws every N seconds from whatever rows exist, for a run that is still writing.
The link bound needs the link bandwidth of the machine the rows come from: with --runs, pass
--linkbench with that machine's experiments/linkbench.py output, or the bound is left out.
"""
import argparse
import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import analyze
from kvoffload.arms import canonical

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP = os.path.join(ROOT, "results", "l40s", "placement_16k")
REPORT_RUNS = [os.path.join(SWEEP, name) for name in (
    "placement_16k.jsonl", "placement_16k_interleaved.jsonl", "placement_16k_rotate_fullcopy.jsonl",
    "placement_16k_rotate_writeback.jsonl", "placement_16k_r27_first.jsonl", "placement_16k_r27_interleaved.jsonl",
    "placement_16k_r27_rotate_fullcopy.jsonl", "placement_16k_r27_rotate_writeback.jsonl")]
PLACEMENTS = [("first", "(a) prefix split", "#8a8984", "s"), ("interleaved", "(b) interleaved", "#2a78d6", "o"),
              ("rotate_writeback", "(c) rotation", "#eb6834", "^"),
              ("rotate_fullcopy", "(d) rotation, full CPU copy", "#1baf7a", "D")]
MODES = [(1, "Ordinary decoding"), (16, "Speculative decoding")]
CONFIG = ["block_size", "resident_mode", "resident_layers", "num_slots"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(patterns) -> pd.DataFrame:
    """Offloaded rows with `overhead` and the all_gpu step time `base_step_ms` of the same prompt, block size
    and file. Rows whose baseline is not written yet are dropped; later files replace earlier ones per config."""
    files = [f for pattern in patterns for f in sorted(glob.glob(pattern))]
    parts = []
    for order, path in enumerate(files):
        if os.path.getsize(path) == 0:
            continue
        d = pd.read_json(path, lines=True)
        if "resident_mode" not in d.columns:
            continue
        d["arm"] = d.arm.map(canonical)
        base = d[d.arm == "all_gpu"].groupby(["block_size", "prompt_idx"]).agg(
            base_tpot_ms=("tpot_ms", "mean"), base_tau=("mean_accept", "mean")).reset_index()
        runs = d[(d.arm == "copy_prefetch") & d.resident_mode.notna()].merge(base, on=["block_size", "prompt_idx"])
        runs["overhead"] = runs.tpot_ms / runs.base_tpot_ms
        runs["base_step_ms"] = runs.base_tpot_ms * runs.base_tau
        runs["file_order"] = order
        parts.append(runs)
    if not parts or all(p.empty for p in parts):
        return pd.DataFrame()
    rows = pd.concat(parts, ignore_index=True)
    return rows[rows.file_order == rows.groupby(CONFIG).file_order.transform("max")]


def summarize(rows: pd.DataFrame, num_slots: int, link_gbps: float) -> pd.DataFrame:
    """Mean overhead, its standard error and the link bound per (block size, placement, layers on the GPU).

    The link bound is the larger of the all-GPU step and the time to fetch the bytes a prefix split copies per
    step at link_gbps, divided by the all-GPU step.
    """
    rows = rows[rows.num_slots == num_slots]
    s = rows.groupby(["block_size", "resident_mode", "resident_layers"]).agg(
        f=("offload_fraction", "mean"), overhead=("overhead", "mean"), se=("overhead", "sem"),
        prompts=("overhead", "size"), step_ms=("base_step_ms", "mean"), h2d_mb=("h2d_mb_per_step", "mean"),
        matches=("matches_hbm", "all")).reset_index()
    static = rows[rows.resident_mode.isin(["first", "interleaved"])].groupby(
        ["block_size", "resident_layers"]).h2d_mb_per_step.mean().rename("static_mb").reset_index()
    s = s.merge(static, on=["block_size", "resident_layers"], how="left")
    fetch_ms = s.static_mb.fillna(s.h2d_mb) / link_gbps
    s["link_bound"] = np.maximum(s.step_ms, fetch_ms) / s.step_ms
    return s.sort_values(["block_size", "resident_mode", "f"])


def plot(s: pd.DataFrame, out: str, title: str) -> None:
    """One panel per decoding mode: overhead against offloaded fraction, one line per placement."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    for ax, (block, name) in zip(axes, MODES):
        m = s[s.block_size == block]
        ax.axhspan(1.0, 1.05, color="0.6", alpha=0.3, lw=0, zorder=0)
        bound = m.groupby("f").link_bound.mean().sort_index().dropna()
        if len(bound):
            ax.plot(bound.index, bound.values, color=INK, ls="--", lw=1, marker="_" if len(bound) == 1 else None,
                    ms=14, label="link bound", zorder=1)
        for mode, label, color, marker in PLACEMENTS:
            p = m[m.resident_mode == mode].sort_values("f")
            if p.empty:
                continue
            ax.errorbar(p.f, p.overhead, yerr=p.se.fillna(0), color=color, marker=marker, ms=5, lw=1.3, capsize=2,
                        label=label, zorder=3)
        ax.set_title(name, fontsize=9.5, color=INK)
        ax.set_xlabel("Fraction of KV cache offloaded", fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Time per token / all-GPU, same mode", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=5, loc="outside upper center", columnspacing=1.2)
    fig.suptitle(title, fontsize=8, color=MUTED, y=-0.04)
    fig.savefig(os.path.join(out, "fig_placement_results.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_placement_results.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw(args, link_gbps: float) -> None:
    """Load, summarize, print and plot once."""
    rows = load(args.runs)
    if rows.empty:
        print("no offloaded rows with an all_gpu baseline yet")
        return
    s = summarize(rows, args.num_slots, link_gbps)
    if s.empty:
        print(f"no rows with --num-slots {args.num_slots} yet")
        return
    table = s.assign(mode=s.block_size.map(dict(MODES)), placement=s.resident_mode.map({p[0]: p[1] for p in PLACEMENTS}))
    print(table[["mode", "placement", "f", "prompts", "overhead", "link_bound", "matches"]]
          .rename(columns={"f": "offloaded", "matches": "output matches all-GPU"}).round(2).to_string(index=False))
    prompts = f"{int(s.prompts.min())}" if s.prompts.min() == s.prompts.max() else f"{int(s.prompts.min())}-{int(s.prompts.max())}"
    link = "" if np.isnan(link_gbps) else f", link {link_gbps:.1f} GB/s"
    plot(s, args.out, f"{prompts} prompt(s) per point, {args.num_slots} buffers{link}; "
                      "gray band: within 5% of nothing offloaded")
    print("wrote", os.path.join(args.out, "fig_placement_results.{png,pdf}"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=REPORT_RUNS, help="run_arms.py result files or globs")
    p.add_argument("--num-slots", type=int, default=2, help="staging or spare buffers of the runs to draw")
    p.add_argument("--linkbench", help="linkbench CSV of the machine the rows come from, for the link bound; "
                                       "defaults to the L40S one for the report's rows and to no bound with --runs")
    p.add_argument("--out", default=os.path.join(ROOT, "figures", "l40s", "figs_placement"))
    p.add_argument("--watch", type=float, default=0, metavar="SECONDS", help="redraw every SECONDS until interrupted")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.linkbench is None and args.runs is REPORT_RUNS:
        args.linkbench = os.path.join(ROOT, "results", "l40s", "linkbench_*.csv")
    link_gbps = analyze.link_bandwidth(args.linkbench)[1] if args.linkbench else float("nan")
    draw(args, link_gbps)
    while args.watch > 0:
        time.sleep(args.watch)
        draw(args, link_gbps)


if __name__ == "__main__":
    main()
