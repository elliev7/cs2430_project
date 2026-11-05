"""
analyze.py -- figures and tables for the midterm report.

  python analyze.py --runs "results/midterm_16k.jsonl" \
                    --linkbench "results/linkbench_*.csv" --out figs

Writes to --out:
  fig_offload_budget.png  Figure 1: ms per generated token vs fraction of KV offloaded
  fig_link_bw.png         supporting: host->GPU bandwidth vs transfer size
  tables.md               Table 2 values (model inputs, offload budgets) and per-config means

Model (report Eqs. 1-2), per decoding mode:
  T(f)    = T + max(0, f*n*b/B_link - eta*T)      step time with fraction f offloaded
  TPOT(f) = T(f) / tau                             tau = 1 for ordinary decoding
  f_N     = B_link * eta * T_N / (n*b)             ordinary-decoding budget
  f_S     = B_link / (n*b) * [(tau*T_N - T_S) + eta*T_S]   speculative budget
where T_N, T_S are all-GPU step times, n*b the KV bytes per sequence, and eta
the fraction of a step that hides transfers. B_link (effective) and eta are fit
together from the offloaded runs; the raw link-bench bandwidth is reported too.

GH200 projection: keep every measured input, change only B_link to
GH200's link/HBM ratio (415.7 GB/s pinned->device, Fusco et al. Fig. 5, over
~4 TB/s HBM) times the local GPU's memory bandwidth (L40S: 864 GB/s), scaled
by the copy efficiency measured on PCIe (effective / raw bandwidth).
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODES = {1: "ordinary", 16: "speculative"}
COLORS = {"ordinary": "tab:blue", "speculative": "tab:orange"}


# ---------------------------------------------------------------- loading
def load_runs(patterns):
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no run files match {patterns}")
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    df = df[df.arm.isin(["hbm", "ours"])].copy()
    df["mode"] = df.block_size.map(lambda b: "ordinary" if b == 1 else "speculative")
    df["tau"] = df["mean_accept"].fillna(1.0)
    df.loc[df["mode"] == "ordinary", "tau"] = 1.0
    df["step_ms"] = df["tpot_ms"] * df["tau"]
    if "offload_fraction" not in df:
        df["offload_fraction"] = np.nan
    df.loc[df.arm == "hbm", "offload_fraction"] = 0.0
    # average KV length during decoding: prompt plus half of the generated tokens
    df["n_ctx"] = df["prompt_tokens"] + df["output_tokens"] / 2
    return df


def link_bandwidth(pattern, layer_bytes):
    files = glob.glob(pattern)
    if not files:
        raise SystemExit(f"no link-bench CSV matches {pattern}")
    lb = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    h2d = lb[(lb.test == "bw") & (lb.direction == "h2d") & (lb.pinned)].copy()
    # use the transfer size closest to one layer's K+V at this context length,
    # measured while the GPU is busy (that is the condition during decoding)
    row = h2d.iloc[(h2d["bytes"] - layer_bytes).abs().argsort().iloc[0]]
    bw = row["gbps_under_gemm"] if not np.isnan(row["gbps_under_gemm"]) else row["gbps"]
    return lb, float(bw), int(row["bytes"])


# ---------------------------------------------------------------- model
def xfer_ms(f, n, b, gbps):
    return f * n * b / (gbps * 1e9) * 1e3


def step_model(T, f, n, b, gbps, eta):
    return T + np.maximum(0.0, xfer_ms(f, n, b, gbps) - eta * T)


def fit_link(df, base, b, bw_raw):
    """Fit the effective link bandwidth and eta jointly from the offloaded runs
    that slowed down: step - T = f*n*b/B_eff - eta*T (least squares, one B_eff
    and one eta shared by both modes). Falls back to the raw link-bench
    bandwidth when too few runs slowed down to fit."""
    rows = []
    for _, r in df[(df.arm == "ours") & (df.offload_fraction > 0.01)].iterrows():
        T = base[r["mode"]]["T"]
        if r.step_ms > 1.03 * T:
            rows.append((r.offload_fraction * r.n_ctx * b / 1e9, -T, r.step_ms - T))
    if len(rows) >= 3:
        X = np.array([[x, t] for x, t, _ in rows])
        y = np.array([v for *_, v in rows])
        (inv_bw, eta), *_ = np.linalg.lstsq(X, y, rcond=None)  # inv_bw in ms per GB
        if inv_bw > 0:
            return 1e3 / inv_bw, float(np.clip(eta, 0, 1)), len(rows), "fit"
    # fallback: raw bandwidth, eta as a lower bound from runs that did not slow down
    lower = [min(1.0, xfer_ms(r.offload_fraction, r.n_ctx, b, bw_raw) / base[r["mode"]]["T"])
             for _, r in df[(df.arm == "ours") & (df.offload_fraction > 0.01)].iterrows()]
    return bw_raw, float(max(lower, default=0.0)), 0, "fallback: raw bandwidth, eta lower bound"


def budgets(base, nb, gbps, eta):
    TN, TS, tau = base["ordinary"]["T"], base["speculative"]["T"], base["speculative"]["tau"]
    scale = gbps * 1e9 / nb / 1e3  # KV fraction the link moves per ms
    fN = scale * eta * TN
    if TS > tau * TN:
        # speculation is slower than ordinary decoding even with nothing offloaded,
        # so it has no offload budget relative to that baseline
        return float(np.clip(fN, 0, 1)), None
    fS = scale * ((tau * TN - TS) + eta * TS)
    return float(np.clip(fN, 0, 1)), float(np.clip(fS, 0, 1))


def measured_crossing(curve, target):
    """First offload fraction where measured ms/token rises above target
    (linear interpolation between measured points)."""
    f, y = curve.index.values, curve.values
    if y[0] > target:
        return 0.0
    for i in range(1, len(f)):
        if y[i] > target:
            return float(f[i - 1] + (target - y[i - 1]) * (f[i] - f[i - 1]) / (y[i] - y[i - 1]))
    return None  # never crosses within the measured range


def model_crossover(base, nbar, b, gbps, eta):
    """Offload fraction above which speculative decoding beats ordinary decoding
    at the same fraction (model). 0.0 = already faster with nothing offloaded."""
    grid = np.linspace(0, 1, 1001)
    tp = {m: step_model(base[m]["T"], grid, nbar, b, gbps, eta) / base[m]["tau"]
          for m in ("ordinary", "speculative")}
    d = tp["speculative"] - tp["ordinary"]
    if d[0] <= 0:
        return 0.0
    idx = np.where(d <= 0)[0]
    return float(grid[idx[0]]) if len(idx) else None


def measured_mode_crossover(df):
    """Same crossover from the measured means (paired by resident-layer setting)."""
    d = df.copy()
    d["R"] = d["resident_layers"].fillna(36) if "resident_layers" in d else 36
    g = d.groupby(["mode", "R"]).agg(f=("offload_fraction", "mean"), t=("tpot_ms", "mean"))
    if not {"ordinary", "speculative"} <= set(g.index.get_level_values(0)):
        return None
    m = g.loc["ordinary"].join(g.loc["speculative"], lsuffix="_o", rsuffix="_s", how="inner")
    m = m.assign(f=(m.f_o + m.f_s) / 2, diff=m.t_s - m.t_o).sort_values("f")
    f, y = m.f.values, m["diff"].values
    if y[0] <= 0:
        return 0.0
    for i in range(1, len(f)):
        if y[i] <= 0:
            return float(f[i - 1] + (0 - y[i - 1]) * (f[i] - f[i - 1]) / (y[i] - y[i - 1]))
    return None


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


def fig_budget(df, base, nbar, b, bw_pcie, bw_proj, eta, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    grid = np.linspace(0, 1, 201)
    for mode in ["ordinary", "speculative"]:
        sub = df[df["mode"] == mode]
        pts = sub.groupby(sub.offload_fraction.round(2)).tpot_ms.agg(["mean", "std"])
        c = COLORS[mode]
        ax.errorbar(pts.index, pts["mean"], yerr=pts["std"].fillna(0), fmt="o", color=c,
                    capsize=3, label=f"{mode}, measured (PCIe)")
        T, tau = base[mode]["T"], base[mode]["tau"]
        ax.plot(grid, step_model(T, grid, nbar, b, bw_pcie, eta) / tau, color=c, lw=1.2,
                label=f"{mode}, model (PCIe)")
        ax.plot(grid, step_model(T, grid, nbar, b, bw_proj, eta) / tau, color=c, lw=1.6, ls="--",
                label=f"{mode}, projected (GH200 ratio)")
    ax.axhline(base["ordinary"]["T"], color="k", lw=1, ls=":",
               label="ordinary, nothing offloaded")
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("fraction of KV cache offloaded")
    ax.set_ylabel("ms per generated token")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_offload_budget.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["results/midterm_16k.jsonl"])
    p.add_argument("--linkbench", default="results/linkbench_*.csv")
    p.add_argument("--c2c-gbps", type=float, default=415.7,
                   help="GH200 pinned->device bandwidth (Fusco et al. 2024, Fig. 5)")
    p.add_argument("--gh200-hbm-gbps", type=float, default=4000.0)
    p.add_argument("--local-hbm-gbps", type=float, default=864.0, help="L40S memory bandwidth")
    p.add_argument("--out", default="figs")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_runs(args.runs)
    b = int(df.kv_bytes_per_token.iloc[0])
    nbar = float(df.n_ctx.mean())
    nb = nbar * b
    layers = 36  # Qwen3-8B
    lb, bw_pcie, bw_bytes = link_bandwidth(args.linkbench, nb / layers)
    ratio = args.c2c_gbps / args.gh200_hbm_gbps
    bw_proj = ratio * args.local_hbm_gbps
    fig_link(lb, args.out)

    hbm = df[df.arm == "hbm"]
    missing = [m for m in MODES.values() if m not in set(hbm["mode"])]
    if missing:
        raise SystemExit(f"need hbm runs for both block sizes 1 and 16; missing {missing}")
    base = {m: {"T": float(g.step_ms.mean()), "tau": float(g.tau.mean()),
                "tpot": float(g.tpot_ms.mean())} for m, g in hbm.groupby("mode")}
    bw_raw = bw_pcie
    bw_pcie, eta, n_fit, how = fit_link(df, base, b, bw_raw)
    # carry the copy efficiency we see on PCIe over to the projected link
    eff = min(1.0, bw_pcie / bw_raw)
    bw_proj = ratio * args.local_hbm_gbps * eff
    fN_p, fS_p = budgets(base, nb, bw_pcie, eta)
    fN_g, fS_g = budgets(base, nb, bw_proj, eta)
    fig_budget(df, base, nbar, b, bw_pcie, bw_proj, eta, args.out)

    # measured crossings of the "ordinary, nothing offloaded" line
    cross = {}
    for mode in ["ordinary", "speculative"]:
        sub = df[df["mode"] == mode]
        curve = sub.groupby(sub.offload_fraction.round(2)).tpot_ms.mean().sort_index()
        c = measured_crossing(curve, base["ordinary"]["tpot"])
        cross[mode] = (f"{c:.2f}" if c is not None else f">= {curve.index.max():.2f} (never crossed)")

    def fmt(x):
        return "never within 0-1" if x is None else f"{x:.2f}"

    def fmt_b(x):
        return "none (slower even with nothing offloaded)" if x is None else f"{x:.2f}"
    xo_meas = measured_mode_crossover(df)
    xo_pcie = model_crossover(base, nbar, b, bw_pcie, eta)
    xo_proj = model_crossover(base, nbar, b, bw_proj, eta)
    off = df[df.arm == "ours"]
    match = off.matches_hbm.dropna()
    speedup = base["ordinary"]["tpot"] / base["speculative"]["tpot"]
    lines = [
        "## Table 2 values (paste into the report)\n",
        "| | PCIe (measured) | GH200 ratio |", "|---|---|---|",
        f"| Effective link bandwidth B_link (GB/s) | {bw_pcie:.1f} | {bw_proj:.1f} |",
        f"| KV per sequence nb (GB) | {nb / 1e9:.2f} | {nb / 1e9:.2f} |",
        f"| Ordinary step T_N (ms) | {base['ordinary']['T']:.1f} | same |",
        f"| Speculative step T_S (ms) | {base['speculative']['T']:.1f} | same |",
        f"| Tokens per step tau | {base['speculative']['tau']:.2f} | same |",
        f"| Hidden fraction eta | {eta:.2f} | same |",
        f"| Offload budget, ordinary f_N | {fN_p:.2f} | {fN_g:.2f} |",
        f"| Offload budget, speculative f_S | {fmt_b(fS_p)} | {fmt_b(fS_g)} |",
        "",
        "## Numbers for the text\n",
        f"- Speculative speedup over ordinary decoding (all on GPU): {speedup:.2f}x "
        f"({base['ordinary']['tpot']:.1f} -> {base['speculative']['tpot']:.1f} ms/token)",
        f"- Raw pinned host->GPU bandwidth (linkbench, GPU busy): {bw_raw:.1f} GB/s; "
        f"link-to-memory ratio 1/{args.local_hbm_gbps / bw_raw:.0f} (GH200: 1/{1 / ratio:.0f})",
        f"- Effective bandwidth and eta: {how}, from {n_fit} slowed-down runs; "
        f"copy efficiency {eff:.2f} applied to the GH200-ratio link "
        f"({ratio * args.local_hbm_gbps:.1f} -> {bw_proj:.1f} GB/s)",
        f"- Measured crossing of the baseline line: ordinary {cross['ordinary']}, "
        f"speculative {cross['speculative']}",
        f"- Model budget on PCIe: ordinary {fN_p:.2f}, speculative {fmt_b(fS_p)}; "
        f"projected at GH200 ratio: ordinary {fN_g:.2f}, speculative {fmt_b(fS_g)}",
        f"- Speculative beats ordinary at the same offload fraction above f = "
        f"{fmt(xo_meas)} (measured), {fmt(xo_pcie)} (model, PCIe), {fmt(xo_proj)} (projected, GH200 ratio)",
        f"- Link bandwidth taken at {bw_bytes / 2**20:.0f} MiB transfers "
        f"(closest to one layer's K+V, {nb / layers / 2**20:.0f} MiB)",
        (f"- Offloaded runs matching all-GPU output token for token: "
         f"{int(match.sum())}/{len(match)}") if len(match) else "- No offloaded runs to compare",
        f"- Prompts: {df.prompt_idx.nunique()}, mean context during decoding {nbar:.0f} tokens",
        "",
        "## Mean over prompts per configuration\n",
        df.groupby(["mode", "arm", df.offload_fraction.round(2)])[
            ["tpot_ms", "step_ms", "tau", "h2d_mb_per_step", "peak_gpu_gib"]
        ].mean().round(2).to_markdown(),
        "",
    ]
    text = "\n".join(lines)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
