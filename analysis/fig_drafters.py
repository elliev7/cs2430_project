"""fig_drafters.py -- figure and tables for the drafter comparison (H6) from run_drafters.py results. No GPU.

  python -m analysis.fig_drafters --results results/a40_flashinfer

Reads <results>/drafters_8k.jsonl and drafters_16k.jsonl (one row per prompt and drafter) and writes to --out,
with <name> the last part of the --results path:
  fig_drafters_<name>.pdf / .png     tau and time per output token by drafter and context (mean, SE, per-prompt dots)
  drafters_<name>_summary.md         the same numbers as a Markdown table
  drafters_<name>_table.tex          the LaTeX table used in the final report
  drafters_<name>_per_prompt.csv     every row, with same_output_as_none (greedy output equals the no-drafter output)
--out defaults to figures/<name>/figs_drafters.
Only drafters that have rows are drawn. Older rows labelled eagle3 are read as eagle3_chain4.

  python -m analysis.fig_drafters --tune results/a40_flashinfer/drafters_tune_8k.jsonl results/a40_flashinfer/drafters_tune_16k.jsonl

prints the EAGLE-3 settings sweep from scripts/run_drafters.sh, one line per setting and context, fastest first.

  python -m analysis.fig_drafters --results results/a40_flashinfer --divergence results/a40_flashinfer/none_logprobs_*.jsonl

prints, for each greedy output that differs from the no-drafter output, the first differing position and how
close the no-drafter model's first and second choices were there.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.run_drafters import canonical_drafter

ORDER = ["none", "eagle3_chain4", "eagle3_tree16", "eagle3_tree32", "eagle3_tuned", "dflash", "dspark"]
NAMES = {"none": "No drafter", "eagle3_chain4": "EAGLE-3 chain, 4 tokens", "eagle3_tree16": "EAGLE-3 tree, 16 tokens",
         "eagle3_tree32": "EAGLE-3 tree, 32 tokens", "eagle3_tuned": "EAGLE-3 tuned", "dflash": "DFlash",
         "dspark": "DSpark"}
COLORS = {"none": "#257de0", "eagle3_chain4": "#f9b48a", "eagle3_tree16": "#f47230", "eagle3_tree32": "#a8430f",
          "eagle3_tuned": "#5c2408", "dflash": "#00b894", "dspark": "#7a5cc7"}
CONTEXTS = ["8k", "16k"]


def load(results_dir: str) -> pd.DataFrame:
    """All drafter rows for 8K and 16K, with same_output_as_none added. Fails if the no-drafter rows are missing."""
    rows = pd.concat([pd.read_json(os.path.join(results_dir, f"drafters_{c}.jsonl"), lines=True) for c in CONTEXTS],
                     ignore_index=True)
    rows["context"] = rows["context"].astype(str)
    rows["drafter"] = rows["drafter"].map(canonical_drafter)
    unknown = sorted(set(rows.drafter) - set(ORDER))
    if unknown:
        raise ValueError(f"drafters {unknown} have no entry in ORDER, NAMES and COLORS in fig_drafters.py")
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


def write_tables(s: pd.DataFrame, out: str, name: str) -> None:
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
    with open(os.path.join(out, f"drafters_{name}_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n\nMean over prompts ± standard error, whole KV cache on the GPU.\n")
    with open(os.path.join(out, f"drafters_{name}_table.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")


def plot(rows: pd.DataFrame, s: pd.DataFrame, out: str, name: str) -> None:
    """Two panels, tau and time per output token, grouped by context, one bar per drafter that has rows."""
    ink, muted = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    drafters = [d for d in ORDER if d in set(rows.drafter)]
    gap = 0.02
    width = 0.84 / len(drafters) - gap
    value_size = 7.5 if len(drafters) <= 3 else 6
    panels = [("tau", "tau_se", "Tokens per verification step (τ)", "{:.2f}"),
              ("tpot_ms", "tpot_se", "Time per output token (ms)", "{:.1f}")]
    for ax, (col, se, label, fmt) in zip(axes, panels):
        for ci, ctx in enumerate(CONTEXTS):
            for di, dr in enumerate(drafters):
                x = ci + (di - (len(drafters) - 1) / 2) * (width + gap)
                pts = rows[(rows.context == ctx) & (rows.drafter == dr)][col]
                if pts.empty:
                    continue
                r = s[(s.context == ctx) & (s.drafter == dr)].iloc[0]
                ax.bar(x, r[col], width, color=COLORS[dr], label=NAMES[dr] if ci == 0 else None, zorder=2)
                ax.scatter(np.full(len(pts), x) + np.linspace(-0.22, 0.22, len(pts)) * width, pts, s=9, color=ink,
                           alpha=0.55, linewidths=0, zorder=3)
                ax.errorbar(x, r[col], yerr=r[se], color=ink, capsize=2.5, lw=1, zorder=4)
                ax.text(x, max(r[col] + r[se], pts.max()) * 1.03, fmt.format(r[col]), ha="center", va="bottom",
                        fontsize=value_size, color=ink)
        ax.set_xticks([0, 1], ["8K context", "16K context"])
        ax.set_ylabel(label)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.5)
    rows_of_legend = -(-len(drafters) // 3)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, 0.9), fontsize=8.5 if rows_of_legend == 1 else 7.5, labelcolor=ink)
    fig.savefig(os.path.join(out, f"fig_drafters_{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, f"fig_drafters_{name}.png"), dpi=200, bbox_inches="tight")


def tune_table(paths) -> pd.DataFrame:
    """Mean over prompts per (context, speculative settings) from sweep files, fastest time per token first."""
    rows = pd.concat([pd.read_json(p, lines=True) for p in paths], ignore_index=True)
    rows["context"] = rows["context"].astype(str)
    for key in ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens"):
        rows[key.removeprefix("speculative_")] = [setting[key] for setting in rows.settings]
    table = (rows.groupby(["context", "drafter", "num_steps", "eagle_topk", "num_draft_tokens"])
                 .agg(tau=("tau", "mean"), step_ms=("step_ms", "mean"), tpot_ms=("tpot_ms", "mean"),
                      tpot_se=("tpot_ms", "sem"), prompts=("prompt_idx", "count"))
                 .reset_index())
    return table.sort_values(["context", "tpot_ms"]).reset_index(drop=True)


def divergence(results_dir: str, logprob_files) -> pd.DataFrame:
    """Where each drafter's greedy output first leaves the no-drafter output, one line per differing prompt.

    logprob_files are no-drafter runs made with run_drafters.py --top-logprobs 2. At the first differing
    position, gap is the no-drafter log-probability of its own token minus that of its second choice, and
    took_second says whether the drafter's token is that second choice.
    """
    rows = load(results_dir)
    if "output_ids" not in rows.columns:
        raise ValueError(f"rows in {results_dir} have no output_ids; rerun with the current run_drafters.py")
    top = pd.concat([pd.read_json(p, lines=True) for p in logprob_files], ignore_index=True)
    top["context"] = top["context"].astype(str)
    top = top.set_index(["context", "prompt_idx"])
    base = rows[rows.drafter == "none"].set_index(["context", "prompt_idx"]).output_ids
    found = []
    for r in rows[(rows.drafter != "none") & rows.output_ids.notna()].itertuples():
        ref = base[(r.context, r.prompt_idx)]
        at = next((i for i, (a, b) in enumerate(zip(ref, r.output_ids)) if a != b), None)
        if at is None:
            continue
        logged = top.loc[(r.context, r.prompt_idx)]
        if logged.output_ids[: at + 1] != ref[: at + 1]:
            raise ValueError(f"the --top-logprobs run differs from the no-drafter run before position {at} "
                             f"({r.context}, prompt {r.prompt_idx}); make both with the same engine arguments")
        (first_lp, _), (second_lp, second_tok) = logged.top_logprobs[at][:2]
        found.append(dict(context=r.context, drafter=r.drafter, prompt_idx=r.prompt_idx, position=at,
                          gap=first_lp - second_lp, took_second=r.output_ids[at] == second_tok))
    return pd.DataFrame(found)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/a40_flashinfer", help="folder with drafters_8k.jsonl and drafters_16k.jsonl")
    p.add_argument("--out", default=None)
    p.add_argument("--tune", nargs="+", metavar="JSONL", help="print the settings sweep in these files and stop")
    p.add_argument("--divergence", nargs="+", metavar="JSONL",
                   help="no-drafter runs made with --top-logprobs 2: print where outputs first differ and stop")
    args = p.parse_args()
    if args.divergence:
        d = divergence(args.results, args.divergence)
        print(d.round(3).to_string(index=False))
        print(d.groupby(["context", "drafter"]).agg(differing=("gap", "size"), median_gap=("gap", "median"),
                                                    max_gap=("gap", "max"), took_second=("took_second", "sum")).round(3))
        return
    if args.tune:
        print(tune_table(args.tune).round(2).to_string(index=False))
        return
    name = os.path.basename(os.path.normpath(args.results))
    args.out = args.out or f"figures/{name}/figs_drafters"
    os.makedirs(args.out, exist_ok=True)
    rows = load(args.results)
    s = summarize(rows)
    rows.to_csv(os.path.join(args.out, f"drafters_{name}_per_prompt.csv"), index=False)
    write_tables(s, args.out, name)
    plot(rows, s, args.out, name)
    print(open(os.path.join(args.out, f"drafters_{name}_summary.md")).read())


if __name__ == "__main__":
    main()
