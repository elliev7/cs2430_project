"""
analyze.py -- turn results/*.jsonl + linkbench CSV into midterm figures and the
go/no-go table.

  python analyze.py --runs results/*.jsonl --linkbench results/linkbench_*.csv \
      [--c2c-gbps <H2D GB/s you cite or measure for NVLink-C2C>] --out figs

Break-even model (state it in the report, it is the decision rule):
  A verify step at context n with offload fraction f must stream
      bytes(f, n) = f * n * kv_bytes_per_token
  host->device. With perfect overlap that is free while bytes / BW <= T_step,
  where T_step = HBM-only time per verify step (= TPOT * mean tokens per step).
  So the largest hideable fraction is
      f* = BW * T_step / (n * kv_bytes_per_token)
  and predicted relative throughput is T_step / max(T_step, bytes / BW).
  Speculative decoding produces `mean_accept` tokens per step, so it pays the
  stream once per ~tau tokens; autoregressive decoding pays it every token.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def ctx_bucket(n):
    for b in (1024, 2048, 4096, 8192, 16384, 32768, 65536):
        if n <= b * 1.15:
            return b
    return n


def load_runs(patterns):
    files = [f for p in patterns for f in glob.glob(p)]
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    df["ctx"] = df["prompt_tokens"].map(ctx_bucket)
    df["mean_accept"] = df["mean_accept"].fillna(1.0)
    df["step_ms"] = df["tpot_ms"] * df["mean_accept"]
    df["variant"] = df.apply(
        lambda r: r["arm"] if r["arm"] != "ours" else
        f"ours R={int(r.get('resident_layers', 0))} S={int(r.get('num_slots', 2))}"
        + ("" if r.get("phase_prefetch", True) else " nophase"), axis=1)
    return df


def link_bw(linkbench):
    lb = pd.concat([pd.read_csv(f) for f in glob.glob(linkbench)])
    bw = lb[(lb.test == "bw") & (lb.pinned)]
    h2d = bw[bw.direction == "h2d"]
    return lb, h2d.gbps.max(), h2d.gbps_under_gemm.max()


def fig_link(lb, out):
    bw = lb[lb.test == "bw"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for (direction, pinned), g in bw.groupby(["direction", "pinned"]):
        g = g.sort_values("bytes")
        label = f"{direction} {'pinned' if pinned else 'pageable'}"
        line, = ax.plot(g.bytes / 2**20, g.gbps, marker="o", label=label)
        ax.plot(g.bytes / 2**20, g.gbps_under_gemm, ls="--", color=line.get_color(), alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("transfer size (MiB)")
    ax.set_ylabel("GB/s")
    ax.set_title("Host<->GPU bandwidth (dashed: concurrent GEMM)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_link_bw.png"), dpi=200)


def table_repro(df):
    h = df[df.arm == "hbm"]
    if h.empty or h.block_size.nunique() < 2:
        return "need hbm runs at block sizes 1 and 16 for the reproduction table\n"
    g = h.groupby(["dataset", "block_size"]).agg(tok_s=("tok_per_s", "mean"), tau=("mean_accept", "mean"))
    lines = ["| dataset | AR tok/s | DFlash tok/s | speedup | tau |", "|---|---|---|---|---|"]
    for ds in g.index.get_level_values(0).unique():
        ar, sp = g.loc[(ds, 1)], g.loc[(ds, g.loc[ds].index.max())]
        lines.append(f"| {ds} | {ar.tok_s:.1f} | {sp.tok_s:.1f} | {sp.tok_s / ar.tok_s:.2f}x | {sp.tau:.2f} |")
    return "\n".join(lines) + "\n"


def relative_to_hbm(df):
    base = (df[df.arm == "hbm"].groupby(["dataset", "prompt_idx", "block_size"])
            [["tok_per_s", "step_ms"]].mean().rename(columns=lambda c: "hbm_" + c))
    out = df.join(base, on=["dataset", "prompt_idx", "block_size"])
    out["rel_tput"] = out["tok_per_s"] / out["hbm_tok_per_s"]
    return out


def fig_arms(rel, out):
    sub = rel[rel.arm.isin(["hf_offload", "ondemand"]) | (rel.variant == "ours R=0 S=2")]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (label, bs_filter) in zip(axes, [("autoregressive (block 1)", 1), ("DFlash (block 16)", None)]):
        g = sub[sub.block_size == 1] if bs_filter == 1 else sub[sub.block_size > 1]
        if g.empty:
            continue
        g.groupby(["ctx", "variant"]).rel_tput.mean().unstack().plot.bar(ax=ax, rot=0)
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_title(label)
        ax.set_xlabel("context (tokens)")
        ax.set_ylabel("throughput / HBM-only")
    fig.suptitle("Full offload (R=0): cost relative to HBM-only")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_arms.png"), dpi=200)


def predicted(step_ms, frac, ctx, kvb, gbps):
    xfer_ms = frac * ctx * kvb / (gbps * 1e9) * 1e3
    return step_ms / max(step_ms, xfer_ms)


def fig_breakeven(rel, bw, c2c, out):
    ours = rel[(rel.arm == "ours") & rel.offload_fraction.notna()]
    if ours.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for (ctx, bs), g in ours.groupby(["ctx", "block_size"]):
        tag = f"{ctx // 1024}k {'AR' if bs == 1 else 'spec'}"
        pts = g.groupby("resident_layers")[["offload_fraction", "rel_tput"]].mean()
        sc = ax.scatter(pts.offload_fraction, pts.rel_tput, label=f"measured {tag}")
        step = g.hbm_step_ms.mean()
        kvb = g.kv_bytes_per_token.iloc[0]
        fr = [i / 50 for i in range(51)]
        ax.plot(fr, [predicted(step, f, ctx, kvb, bw) for f in fr], color=sc.get_facecolor()[0], lw=1)
        if c2c:
            ax.plot(fr, [predicted(step, f, ctx, kvb, c2c) for f in fr], color=sc.get_facecolor()[0],
                    ls=":", lw=1.5)
    ax.set_xlabel("achieved offload fraction")
    ax.set_ylabel("throughput / HBM-only")
    ax.set_ylim(0, max(1.1, 1.05 * ours.groupby(["ctx", "block_size", "resident_layers"]).rel_tput.mean().max()))
    ax.set_title(f"Break-even (solid: model @ {bw:.0f} GB/s" + (f", dotted: @ {c2c:.0f} GB/s)" if c2c else ")"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_breakeven.png"), dpi=200)


def table_gonogo(rel, bw, c2c):
    h = rel[rel.arm == "hbm"]
    if h.empty:
        return ""
    kvb = h.kv_bytes_per_token.iloc[0]
    lines = ["| ctx | mode | HBM step ms | tokens/step | KV GB | f* measured link | f* C2C | ours R=0 rel. tput |",
             "|---|---|---|---|---|---|---|---|"]
    for (ctx, bs), g in h.groupby(["ctx", "block_size"]):
        step, tau = g.step_ms.mean(), g.mean_accept.mean()
        kv = ctx * kvb
        fstar = min(1.0, bw * 1e9 * step / 1e3 / kv)
        fc2c = f"{min(1.0, c2c * 1e9 * step / 1e3 / kv):.2f}" if c2c else "-"
        m = rel[(rel.variant == "ours R=0 S=2") & (rel.ctx == ctx) & (rel.block_size == bs)].rel_tput.mean()
        lines.append(f"| {ctx} | {'AR' if bs == 1 else 'spec'} | {step:.1f} | {tau:.2f} | {kv / 1e9:.2f} | "
                     f"{fstar:.2f} | {fc2c} | {m:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["results/*.jsonl"])
    p.add_argument("--linkbench", default="results/linkbench_*.csv")
    p.add_argument("--c2c-gbps", type=float, default=None,
                   help="H2D GB/s for the C2C projection; cite your source or measure it")
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    lb, bw, bw_busy = link_bw(args.linkbench)
    fig_link(lb, args.out)
    print(f"measured pinned H2D: {bw:.1f} GB/s peak, {bw_busy:.1f} GB/s under concurrent GEMM")

    df = load_runs(args.runs)
    rel = relative_to_hbm(df)
    mismatches = rel[(rel.matches_hbm == False) & (rel.arm != "hbm")]  # noqa: E712
    if len(mismatches):
        print(f"WARNING: {len(mismatches)} offloaded runs produced different tokens than HBM-only")
    checked = rel[(rel.arm != "hbm") & rel.matches_hbm.notna()]
    n_match = int((checked.matches_hbm == True).sum())  # noqa: E712
    match_line = (f"Token match vs HBM-only: {n_match}/{len(checked)} offloaded runs identical"
                  + (f" ({100 * n_match / len(checked):.1f}%)\n" if len(checked) else "\n"))
    print(match_line, end="")
    fig_arms(rel, args.out)
    fig_breakeven(rel, bw_busy, args.c2c_gbps, args.out)

    report = ["## Correctness\n", match_line, "\n## Baseline reproduction\n", table_repro(df),
              "\n## Go/no-go: largest hideable offload fraction f*\n",
              f"(link = {bw_busy:.1f} GB/s pinned H2D under concurrent GEMM)\n\n",
              table_gonogo(rel, bw_busy, args.c2c_gbps),
              "\n## Mean over prompts by variant\n",
              rel.groupby(["ctx", "block_size", "variant"])[
                  ["tok_per_s", "rel_tput", "mean_accept", "h2d_mb_per_step", "d2h_mb_per_step",
                   "peak_gpu_gib"]].mean().round(2).to_markdown(), "\n"]
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write("".join(report))
    print("".join(report))


if __name__ == "__main__":
    main()
