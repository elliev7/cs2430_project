"""
analyze.py -- figures and tables for the midterm report.

  python -m analysis.analyze --runs results/midterm_8k.jsonl \
                    --linkbench "results/linkbench_*.csv" --out figures/figs_8k

Writes to --out:
  fig_offload_budget.png  Figure 1: ms per generated token vs fraction of KV offloaded
                          (points: mean over prompts; bars: standard error; gray band:
                          within --tolerance of ordinary decoding with nothing offloaded)
  fig_link_bw.png         supporting: host->GPU bandwidth vs transfer size
  tables.md               Table 2 values and the numbers for the results text

Model: a per-layer simulation of the prefetch pipeline, with no fitted parameters.
  * Layers 0..R-1 keep their KV on the GPU; the last L-R are fetched from host
    memory over one copy stream, one layer at a time (t = layer bytes / link bw).
  * A ring of S staging slots (S=2 in our runs): the first S fetches start at the
    verify->draft boundary; fetch k starts once compute reaches offloaded layer
    k-S+1 (its slot is free) and the previous fetch has finished.
  * Each layer computes for c = T/L, where T is the all-GPU step time measured for
    that prompt; a layer waits for its own fetch.
  Time per token = simulated step / tau, computed per prompt and then averaged.
  Inputs: T and tau from the all-GPU runs, link bandwidth from linkbench.py.
  GH200 projection: the same model with the link set to GH200's link/HBM ratio
  (415.7 GB/s pinned->device, Fusco et al. 2024 Fig. 5, over ~4 TB/s HBM) times
  the local GPU's memory bandwidth (L40S: 864 GB/s).

Offload budget: the largest offloaded fraction at which a mode stays within
--tolerance (default 5%) of ordinary decoding with nothing offloaded.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kvoffload.arms import canonical  # noqa: E402

LAYERS = 36  # Qwen3-8B
COLORS = {"ordinary": "tab:blue", "speculative": "tab:orange"}


# ---------------------------------------------------------------- loading
def load_runs(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no run files match {patterns}")
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    df["arm"] = df["arm"].map(canonical)
    df = df[df.arm.isin(["all_gpu", "copy_prefetch"])].copy()
    other = sorted(set(df["resident_mode"].dropna()) - {"first"}) if "resident_mode" in df else []
    if other:
        raise SystemExit(f"analyze.py models the prefix split (resident_mode 'first') only; "
                         f"these runs also hold {other}: pass prefix-split runs only")
    df["mode"] = np.where(df.block_size == 1, "ordinary", "speculative")
    df["tau"] = df["mean_accept"].fillna(1.0)
    df.loc[df["mode"] == "ordinary", "tau"] = 1.0
    df["step_ms"] = df["tpot_ms"] * df["tau"]
    if "resident_layers" not in df:
        df["resident_layers"] = np.nan
    df["R"] = df["resident_layers"].fillna(LAYERS).astype(int)
    if "offload_fraction" not in df:
        df["offload_fraction"] = np.nan
    df.loc[df.arm == "all_gpu", "offload_fraction"] = 0.0
    df["n_ctx"] = df["prompt_tokens"] + df["output_tokens"] / 2  # mean KV length while decoding
    return df


def link_bandwidth(pattern):
    files = glob.glob(pattern)
    if not files:
        raise SystemExit(f"no link-bench CSV matches {pattern}")
    lb = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    h2d = lb[(lb.test == "bw") & (lb.direction == "h2d") & (lb.pinned)]
    band = h2d[(h2d.bytes >= 16 * 2**20) & (h2d.bytes <= 256 * 2**20)]
    col = "gbps_under_gemm" if band["gbps_under_gemm"].notna().all() else "gbps"
    return lb, float(band[col].median())


# ---------------------------------------------------------------- model
def pipeline_step(T, R, t, slots=2, L=LAYERS):
    """Simulated step time (ms) with layers R..L-1 offloaded; t = ms per layer fetch."""
    c, n_off = T / L, L - R
    if n_off <= 0:
        return T
    copy_free, done = 0.0, []

    def issue(at):
        nonlocal copy_free
        start = max(at, copy_free)
        copy_free = start + t
        done.append(copy_free)

    for _ in range(min(slots, n_off)):  # issued at the verify->draft boundary
        issue(0.0)
    now = R * c  # resident layers
    for j in range(n_off):
        while len(done) < min(j + slots, n_off):
            issue(now)
        now = max(now, done[j]) + c
    return now


class Model:
    def __init__(self, df, b, slots):
        hbm = df[df.arm == "all_gpu"]
        self.b, self.slots = b, slots
        self.prompts = {m: g[["step_ms", "tau", "n_ctx"]].to_numpy() for m, g in hbm.groupby("mode")}
        r0 = df[(df.arm == "copy_prefetch") & (df.R == 0)].offload_fraction
        self.f_full = float(r0.mean()) if len(r0) else 1.0

    def frac(self, R):
        return (LAYERS - R) / LAYERS * self.f_full

    def tpot(self, mode, R, gbps):
        out = []
        for T, tau, n in self.prompts[mode]:
            t = n * self.b / LAYERS / (gbps * 1e9) * 1e3
            out.append(pipeline_step(T, R, t, self.slots) / tau)
        return float(np.mean(out))

    def curve(self, mode, gbps):
        Rs = list(range(LAYERS, -1, -1))
        return np.array([self.frac(R) for R in Rs]), np.array([self.tpot(mode, R, gbps) for R in Rs])


def budget(f, y, limit):
    """Largest offloaded fraction (interpolated) before y first exceeds limit."""
    if y[0] > limit:
        return None
    for i in range(1, len(f)):
        if y[i] > limit:
            return float(f[i - 1] + (limit - y[i - 1]) * (f[i] - f[i - 1]) / (y[i] - y[i - 1]))
    return float(f[-1])


def crossover(f, y_spec, y_ord):
    """Smallest offloaded fraction at which speculative is no slower than ordinary."""
    d = y_spec - y_ord
    if d[0] <= 0:
        return 0.0
    for i in range(1, len(f)):
        if d[i] <= 0:
            return float(f[i - 1] + (0 - d[i - 1]) * (f[i] - f[i - 1]) / (d[i] - d[i - 1]))
    return None


def measured_curves(df):
    g = df.groupby(["mode", "R"]).agg(f=("offload_fraction", "mean"), t=("tpot_ms", "mean"),
                                      sd=("tpot_ms", "std"), n=("tpot_ms", "size")).reset_index()
    g["se"] = g.sd / np.sqrt(g.n)  # standard error of the mean across prompts
    return {m: s.sort_values("f") for m, s in g.groupby("mode")}


# ---------------------------------------------------------------- figures
def fig_link(lb, out):
    bw = lb[lb.test == "bw"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for (direction, pinned), g in bw.groupby(["direction", "pinned"]):
        g = g.sort_values("bytes")
        line, = ax.plot(g.bytes / 2**20, g.gbps, marker="o",
                        label=f"{direction} {'pinned' if pinned else 'pageable'}")
        ax.plot(g.bytes / 2**20, g.gbps_under_gemm, ls="--", color=line.get_color(), alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("transfer size (MiB)")
    ax.set_ylabel("GB/s")
    ax.set_title("Host<->GPU bandwidth (dashed: GPU busy with GEMM)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_link_bw.png"), dpi=200)
    plt.close(fig)


def fig_budget(meas, model, bw_pcie, bw_proj, baseline, tol, out):
    fig, ax = plt.subplots(figsize=(4.4, 3.5))  # sized for a half-page-width panel
    # reference for budgets: within tol of ordinary decoding with nothing offloaded
    ax.axhspan(baseline, baseline * (1 + tol), color="0.6", alpha=0.35, lw=0, zorder=0)
    for mode in ["ordinary", "speculative"]:
        c = COLORS[mode]
        if mode in meas:
            m = meas[mode]
            ax.errorbar(m.f, m.t, yerr=m.se.fillna(0), fmt="o", color=c, capsize=3,
                        label=f"{mode}, measured (PCIe)")
        f, y = model.curve(mode, bw_pcie)
        ax.plot(f, y, color=c, lw=1.2, label=f"{mode}, model (PCIe)")
        f, y = model.curve(mode, bw_proj)
        ax.plot(f, y, color=c, lw=1.6, ls="--", label=f"{mode}, model (GH200 ratio)")
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("fraction of KV cache offloaded")
    ax.set_ylabel("ms per generated token")
    # compact legend; the report caption explains the line styles:
    # points = measured (PCIe), solid = model (PCIe), dashed = model (GH200 ratio),
    # gray band = within tol of ordinary decoding with nothing offloaded
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=COLORS[m], marker="o", label=m) for m in ("ordinary", "speculative")]
    handles.append(Patch(facecolor="0.6", alpha=0.35,
                         label=f"baseline (+{100 * tol:.0f}%)"))
    # legend above the axes so it never covers data
    ax.legend(handles=handles, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, frameon=False, handlelength=1.6, columnspacing=1.0)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_offload_budget.png"), dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["results/midterm_8k.jsonl"])
    p.add_argument("--linkbench", default="results/linkbench_*.csv")
    p.add_argument("--c2c-gbps", type=float, default=415.7,
                   help="GH200 pinned->device bandwidth (Fusco et al. 2024, Fig. 5)")
    p.add_argument("--gh200-hbm-gbps", type=float, default=4000.0)
    p.add_argument("--local-hbm-gbps", type=float, default=864.0, help="L40S memory bandwidth")
    p.add_argument("--slots", type=int, default=2, help="staging slots used in the runs")
    p.add_argument("--tolerance", type=float, default=0.05,
                   help="budget = stay within this fraction of ordinary decoding, nothing offloaded")
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_runs(args.runs)
    hbm = df[df.arm == "all_gpu"]
    if set(hbm["mode"]) != {"ordinary", "speculative"}:
        raise SystemExit("need all-GPU (hbm) runs at block sizes 1 and 16")
    b = int(df.kv_bytes_per_token.iloc[0])
    lb, bw_pcie = link_bandwidth(args.linkbench)
    ratio = args.c2c_gbps / args.gh200_hbm_gbps
    bw_proj = ratio * args.local_hbm_gbps
    fig_link(lb, args.out)

    model = Model(df, b, args.slots)
    meas = measured_curves(df)
    baseline = float(hbm[hbm["mode"] == "ordinary"].tpot_ms.mean())
    limit = (1 + args.tolerance) * baseline
    fig_budget(meas, model, bw_pcie, bw_proj, baseline, args.tolerance, args.out)

    # model validation on PCIe: predicted vs measured mean ms/token per configuration
    errs = []
    for mode, m in meas.items():
        for _, r in m.iterrows():
            pred = model.tpot(mode, int(r.R), bw_pcie)
            errs.append(abs(pred - r.t) / r.t)
    err_mean, err_max = 100 * np.mean(errs), 100 * np.max(errs)

    res = {}
    for name, bw in [("pcie", bw_pcie), ("gh200", bw_proj)]:
        (f, yo), (_, ys) = model.curve("ordinary", bw), model.curve("speculative", bw)
        res[name] = dict(bo=budget(f, yo, limit), bs=budget(f, ys, limit), x=crossover(f, ys, yo))
    mo, ms_ = meas.get("ordinary"), meas.get("speculative")
    meas_bo = budget(mo.f.values, mo.t.values, limit)
    meas_bs = budget(ms_.f.values, ms_.t.values, limit)
    pair = mo.merge(ms_, on="R", suffixes=("_o", "_s")).assign(f=lambda d: (d.f_o + d.f_s) / 2)
    pair = pair.sort_values("f")
    meas_x = crossover(pair.f.values, pair.t_s.values, pair.t_o.values)

    def fb(x):
        return "none" if x is None else f"{x:.2f}"

    def fx(x):
        return "never" if x is None else f"{x:.2f}"

    TN = float(hbm[hbm["mode"] == "ordinary"].step_ms.mean())
    TS = float(hbm[hbm["mode"] == "speculative"].step_ms.mean())
    tau = float(hbm[hbm["mode"] == "speculative"].tau.mean())
    spec_tpot = float(hbm[hbm["mode"] == "speculative"].tpot_ms.mean())
    nbar = float(df.n_ctx.mean())
    nb = nbar * b
    t_pcie = nb / LAYERS / (bw_pcie * 1e9) * 1e3
    t_proj = nb / LAYERS / (bw_proj * 1e9) * 1e3
    match = df[df.arm == "copy_prefetch"].matches_hbm.dropna()

    lines = [
        "## Table 2 values (paste into the report)\n",
        "| | PCIe (measured) | GH200 ratio (model) |", "|---|---|---|",
        f"| Link bandwidth (GB/s) | {bw_pcie:.1f} | {bw_proj:.1f} |",
        f"| KV per sequence (GB) | {nb / 1e9:.2f} | {nb / 1e9:.2f} |",
        f"| Fetch time per layer (ms) | {t_pcie:.2f} | {t_proj:.2f} |",
        f"| Ordinary step T_N (ms) | {TN:.1f} | same |",
        f"| Speculative step T_S (ms) | {TS:.1f} | same |",
        f"| Tokens per step tau | {tau:.2f} | same |",
        f"| Offload budget, ordinary | {fb(meas_bo)} | {fb(res['gh200']['bo'])} |",
        f"| Offload budget, speculative | {fb(meas_bs)} | {fb(res['gh200']['bs'])} |",
        f"| Speculative beats ordinary above | {fx(meas_x)} | {fx(res['gh200']['x'])} |",
        "",
        f"(Budget = largest offloaded fraction staying within {100 * args.tolerance:.0f}% of "
        f"ordinary decoding with nothing offloaded, {baseline:.1f} ms/token; 'none' = already "
        f"above that with nothing offloaded. Crossover 'never' = speculative stays slower.)",
        "",
        "## Numbers for the text\n",
        f"- All on GPU: ordinary {baseline:.1f} ms/token, speculative {spec_tpot:.1f} ms/token "
        f"-> speculative is {baseline / spec_tpot:.2f}x the speed of ordinary",
        f"- Link-to-memory ratio: {bw_pcie:.1f}/{args.local_hbm_gbps:.0f} = "
        f"1/{args.local_hbm_gbps / bw_pcie:.0f} (GH200: 1/{1 / ratio:.0f})",
        f"- Per-layer fetch {t_pcie:.2f} ms on PCIe vs per-layer compute "
        f"{TN / LAYERS:.2f} ms (ordinary) / {TS / LAYERS:.2f} ms (speculative); "
        f"at GH200 ratio the fetch is {t_proj:.2f} ms",
        f"- Model validation (no fitted parameters): mean |error| {err_mean:.1f}%, "
        f"max {err_max:.1f}% over {len(errs)} measured configurations",
        f"- Budgets on PCIe: measured ordinary {fb(meas_bo)}, speculative {fb(meas_bs)}; "
        f"model ordinary {fb(res['pcie']['bo'])}, speculative {fb(res['pcie']['bs'])}",
        f"- Budgets at GH200 ratio (model): ordinary {fb(res['gh200']['bo'])}, "
        f"speculative {fb(res['gh200']['bs'])}",
        f"- Speculative beats ordinary at the same offloaded fraction above: measured {fx(meas_x)}, "
        f"model PCIe {fx(res['pcie']['x'])}, model GH200 ratio {fx(res['gh200']['x'])}",
        (f"- Offloaded runs matching all-GPU output token for token: {int(match.sum())}/{len(match)}"
         if len(match) else "- No offloaded runs to compare"),
        f"- Prompts: {df.prompt_idx.nunique()}, mean context while decoding {nbar:.0f} tokens",
        "",
        "## Mean over prompts per configuration (R = layers kept on the GPU)\n",
        df.groupby(["mode", "arm", "R"]).agg(
            offload_fraction=("offload_fraction", "mean"), tpot_ms=("tpot_ms", "mean"),
            step_ms=("step_ms", "mean"), tau=("tau", "mean"),
            h2d_mb_per_step=("h2d_mb_per_step", "mean")).round(2)
        .sort_values(["mode", "arm", "offload_fraction"]).to_markdown(),
        "",
    ]
    text = "\n".join(lines)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
