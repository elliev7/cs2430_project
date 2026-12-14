"""fig_drafters.py -- figure and tables for the drafter comparison (H6) from run_drafters.py results. No GPU.

  python -m analysis.fig_drafters --results results/a40 --out figures/a40/figs_drafters

Reads <results>/drafters_8k.jsonl and drafters_16k.jsonl (one row per prompt and drafter) and writes to --out:
  fig_drafters_a40.pdf / .png     tau and time per output token by drafter and context (mean, SE, per-prompt dots)
  drafters_a40_summary.md         the same numbers as a Markdown table
  drafters_a40_table.tex          the LaTeX table used in the final report
  drafters_a40_per_prompt.csv     every row, with same_output_as_none (greedy output equals the no-drafter output)
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["none", "eagle3", "dflash"]
NAMES = {"none": "No drafter", "eagle3": "EAGLE-3", "dflash": "DFlash"}
COLORS = {"none": "#257de0", "eagle3": "#f47230", "dflash": "#00b894"}
CONTEXTS = ["8k", "16k"]


def load(results_dir: str) -> pd.DataFrame:
    """All drafter rows for 8K and 16K, with same_output_as_none added. Fails if the no-drafter rows are missing."""
    rows = pd.concat([pd.read_json(os.path.join(results_dir, f"drafters_{c}.jsonl"), lines=True) for c in CONTEXTS],
                     ignore_index=True)
    rows["context"] = rows["context"].astype(str)
    base = rows[rows.drafter == "none"].set_index(["context", "prompt_idx"]).out_hash
    if base.empty:
        raise ValueError("no rows with drafter 'none': run run_drafters.py with --drafter none first")
    rows["same_output_as_none"] = [h == base[(c, i)] for c, i, h in zip(rows.context, rows.prompt_idx, rows.out_hash)]
    return rows


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard error over prompts per (context, drafter), in report order."""
    s = (rows.groupby(["context", "drafter"])
             .agg(tau=("tau", "mean"), tau_se=("tau", "sem"), step_ms=("step_ms", "mean"),
                  tpot_ms=("tpot_ms", "mean"), tpot_se=("tpot_ms", "sem"),
                  same_output=("same_output_as_none", "sum"), prompts=("prompt_idx", "count"))
             .reset_index())
    s["_c"] = s.context.map({c: i for i, c in enumerate(CONTEXTS)})
    s["_d"] = s.drafter.map({d: i for i, d in enumerate(ORDER)})
    return s.sort_values(["_c", "_d"]).drop(columns=["_c", "_d"]).reset_index(drop=True)


def write_tables(s: pd.DataFrame, out: str) -> None:
    """Markdown and LaTeX versions of the summary table."""
    md = ["| Context | Drafter | τ (tokens/step) | Step (ms) | Time per token (ms) | Same output as no drafter |",
          "| --- | --- | --- | --- | --- | --- |"]
    tex = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r" & Drafter & $\tau$ & Step (ms) & ms/token & Same output \\", r"\midrule"]
    for _, r in s.iterrows():
        md.append(f"| {r.context.upper()} | {NAMES[r.drafter]} | {r.tau:.2f} ± {r.tau_se:.2f} | {r.step_ms:.1f} | "
                  f"{r.tpot_ms:.1f} ± {r.tpot_se:.1f} | {int(r.same_output)}/{int(r.prompts)} |")
        tex.append(f"{r.context.upper()} & {NAMES[r.drafter]} & {r.tau:.2f} & {r.step_ms:.1f} & {r.tpot_ms:.1f} & "
                   f"{int(r.same_output)}/{int(r.prompts)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "drafters_a40_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n\nMean over prompts ± standard error, whole KV cache on the GPU.\n")
    with open(os.path.join(out, "drafters_a40_table.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")


def plot(rows: pd.DataFrame, s: pd.DataFrame, out: str) -> None:
    """Two panels, tau and time per output token, grouped by context, one bar per drafter."""
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    width, gap = 0.26, 0.02
    panels = [("tau", "tau_se", "Tokens per verification step (τ)", "{:.2f}"),
              ("tpot_ms", "tpot_se", "Time per output token (ms)", "{:.1f}")]
    for ax, (col, se, label, fmt) in zip(axes, panels):
        for ci, ctx in enumerate(CONTEXTS):
            for di, dr in enumerate(ORDER):
                x = ci + (di - 1) * (width + gap)
                r = s[(s.context == ctx) & (s.drafter == dr)].iloc[0]
                pts = rows[(rows.context == ctx) & (rows.drafter == dr)][col]
                ax.bar(x, r[col], width, color=COLORS[dr], label=NAMES[dr] if ci == 0 else None, zorder=2)
                ax.scatter(np.full(len(pts), x) + np.linspace(-0.06, 0.06, len(pts)), pts, s=9, color=ink,
                           alpha=0.55, linewidths=0, zorder=3)
                ax.errorbar(x, r[col], yerr=r[se], color=ink, capsize=2.5, lw=1, zorder=4)
                ax.text(x, max(r[col] + r[se], pts.max()) * 1.03, fmt.format(r[col]), ha="center", va="bottom",
                        fontsize=7.5, color=ink)
        ax.set_xticks([0, 1], ["8K context", "16K context"])
        ax.set_ylabel(label)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.5)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), fontsize=8.5, labelcolor=ink)
    fig.savefig(os.path.join(out, "fig_drafters_a40.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, "fig_drafters_a40.png"), dpi=200, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/a40", help="folder with drafters_8k.jsonl and drafters_16k.jsonl")
    p.add_argument("--out", default="figures/a40/figs_drafters")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = load(args.results)
    s = summarize(rows)
    rows.to_csv(os.path.join(args.out, "drafters_a40_per_prompt.csv"), index=False)
    write_tables(s, args.out)
    plot(rows, s, args.out)
    print(open(os.path.join(args.out, "drafters_a40_summary.md")).read())


if __name__ == "__main__":
    main()
