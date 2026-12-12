"""
simulate.py -- copy vs. zero-copy KV offload, layer-by-layer step simulator. No GPU.

  python -m analysis.simulate --runs results/midterm_8k.jsonl  --layer-times results/layer_times_8k.jsonl  --out figures/figs_zc_8k
  python -m analysis.simulate --runs results/midterm_16k.jsonl --layer-times results/layer_times_16k.jsonl --out figures/figs_zc_16k
  # before measure_layers.py has run on the L40S:
  python -m analysis.simulate --runs results/midterm_16k.jsonl --placeholder-attn --out figures/figs_zc_16k

Two branches, same inputs (T and tau per prompt from the all-GPU runs, link bandwidth
from linkbench.py, KV bytes per token from the model config):

  copy       analyze.pipeline_step, imported and unchanged: one copy stream, a ring of
             S staging slots, the first S fetches issued at the verify->draft boundary,
             each layer waits for its own fetch.
  zero_copy  no staging slots, no copy queue, nothing overlaps drafting or earlier
             layers. A resident layer takes c = T/L. An offloaded layer takes
                 c_other + max(c_attn, t / eta)
             with c_attn measured per layer and prompt (measure_layers.py) and
             c_other = c - c_attn, so the per-step work outside the layers (drafter,
             lm_head, sampling) stays in "other" exactly as the copy branch keeps it in
             c, and f = 0 reproduces T in both branches.

eta is the ONLY assumed parameter: the fraction of link bandwidth that in-kernel loads
from host memory achieve, relative to the copy engine. Everything that prints it says so.

Staging GPU memory, as a function of batch size B:
  copy       S * B * n_ctx * b / L   (S slots, each one layer of B sequences' KV)
  zero_copy  0

Outputs in --out: fig_offload_budget_zc.png, tables.md, zc_results.json.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.analyze import (COLORS, LAYERS, budget, crossover, link_bandwidth, load_runs,  # noqa: E402
                     measured_curves)
from analysis.analyze import pipeline_step as copy_step  # noqa: E402  (the copy branch, unchanged)

ETA_NOTE = "eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter)"
BRANCHES = ("copy", "zero_copy")


# ---------------------------------------------------------------- model
def zero_copy_step(T, R, t, c_attn, eta, L=LAYERS):
    """Simulated step time (ms): layers 0..R-1 resident at c = T/L each; layers R..L-1
    read their KV in place at c_other + max(c_attn, t/eta). c_attn is per layer (ms);
    it is clamped at c so that c_other >= 0 (a warning is counted by the caller)."""
    c_attn = np.asarray(c_attn, dtype=float)
    if c_attn.shape != (L,):
        raise ValueError(f"c_attn must have shape ({L},), got {c_attn.shape}")
    if eta <= 0:
        raise ValueError("eta must be positive")
    c = T / L
    a = np.minimum(c_attn, c)
    off = a[R:]
    return float(R * c + np.sum((c - off) + np.maximum(off, t / eta)))


def staging_bytes(branch, B, n_ctx, b, slots=2, L=LAYERS):
    """GPU bytes held by staging buffers for a batch of B sequences of n_ctx tokens."""
    if branch == "copy":
        return slots * B * n_ctx * b / L
    if branch == "zero_copy":
        return 0.0
    raise ValueError(branch)


def placeholder_attn(n_ctx, b, hbm_gbps, L=LAYERS):
    """PLACEHOLDER c_attn until measure_layers.py has run: the HBM roofline time to read
    one layer's KV once (n_ctx*b/L bytes at hbm_gbps). A lower bound on the real
    attention time, hence conservative for zero-copy (max(c_attn, t/eta) -> t/eta)."""
    return np.full(L, n_ctx * b / L / (hbm_gbps * 1e9) * 1e3)


def load_layer_times(path, runs):
    """-> {(mode, prompt_idx): c_attn[L] in ms}; checks the prompts match the runs file."""
    lt = pd.read_json(path, lines=True)
    lt["mode"] = np.where(lt.block_size == 1, "ordinary", "speculative")
    table, mismatched = {}, []
    hbm = runs[runs.arm == "all_gpu"].set_index(["mode", "prompt_idx"])
    for (mode, pi), g in lt.groupby(["mode", "prompt_idx"]):
        g = g.sort_values("layer")
        if list(g.layer) != list(range(LAYERS)):
            raise SystemExit(f"{path}: {mode} prompt {pi} does not have all {LAYERS} layers")
        if (mode, pi) in hbm.index and int(g.prompt_tokens.iloc[0]) != int(hbm.loc[(mode, pi)].prompt_tokens):
            mismatched.append((mode, int(pi)))
        table[(mode, int(pi))] = g.c_attn_ms.to_numpy(dtype=float)
    if mismatched:
        raise SystemExit(f"{path}: prompt lengths differ from the runs file for {mismatched}; "
                         "measure_layers.py must use the same dataset, seed and --max-samples")
    return table


class Simulator:
    def __init__(self, df, b, slots, c_attn_of, attn_scale=1.0):
        """c_attn_of(mode, prompt_idx, n_ctx) -> c_attn[L] in ms."""
        hbm = df[df.arm == "all_gpu"]
        self.b, self.slots, self.attn_scale = b, slots, attn_scale
        self.prompts = {m: [(int(r.prompt_idx), float(r.step_ms), float(r.tau), float(r.n_ctx))
                            for r in g.itertuples()] for m, g in hbm.groupby("mode")}
        r0 = df[(df.arm == "copy_prefetch") & (df.R == 0)].offload_fraction
        self.f_full = float(r0.mean()) if len(r0) else 1.0
        self.c_attn_of = c_attn_of
        self.clamped = set()  # (mode, prompt, layer) whose c_attn exceeded T/L (clamped to T/L)

    def frac(self, R):
        return (LAYERS - R) / LAYERS * self.f_full

    def fetch_ms(self, n_ctx, gbps):
        return n_ctx * self.b / LAYERS / (gbps * 1e9) * 1e3

    def c_attn(self, mode, pi, n_ctx):
        return self.c_attn_of(mode, pi, n_ctx) * self.attn_scale

    def tpot(self, mode, R, gbps, branch="copy", eta=1.0):
        out = []
        for pi, T, tau, n in self.prompts[mode]:
            t = self.fetch_ms(n, gbps)
            if branch == "copy":
                s = copy_step(T, R, t, self.slots)
            elif branch == "zero_copy":
                a = self.c_attn(mode, pi, n)
                self.clamped.update((mode, pi, int(j)) for j in np.flatnonzero(a > T / LAYERS))
                s = zero_copy_step(T, R, t, a, eta)
            else:
                raise ValueError(branch)
            out.append(s / tau)
        return float(np.mean(out))

    def curve(self, mode, gbps, branch="copy", eta=1.0):
        Rs = list(range(LAYERS, -1, -1))
        return (np.array([self.frac(R) for R in Rs]),
                np.array([self.tpot(mode, R, gbps, branch, eta) for R in Rs]))

    def attn_share(self, mode):
        """Mean over prompts and layers of c_attn / (T/L)."""
        vals = [np.mean(np.minimum(self.c_attn(mode, pi, n), T / LAYERS)) / (T / LAYERS)
                for pi, T, tau, n in self.prompts[mode]]
        return float(np.mean(vals))


# ---------------------------------------------------------------- figure
def fig_budget_zc(meas, sim, bw_pcie, bw_proj, baseline, tol, etas, out, attn_label):
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    ax.axhspan(baseline, baseline * (1 + tol), color="0.6", alpha=0.35, lw=0, zorder=0)
    eta_lo, eta_hi = min(etas), max(etas)
    for mode in ["ordinary", "speculative"]:
        c = COLORS[mode]
        if mode in meas:
            m = meas[mode]
            ax.errorbar(m.f, m.t, yerr=m.se.fillna(0), fmt="o", color=c, capsize=3, ms=5)
        f, y = sim.curve(mode, bw_pcie, "copy")
        ax.plot(f, y, color=c, lw=1.2)
        f, y = sim.curve(mode, bw_proj, "copy")
        ax.plot(f, y, color=c, lw=1.6, ls="--")
        f, y_hi = sim.curve(mode, bw_proj, "zero_copy", eta_hi)
        ax.plot(f, y_hi, color=c, lw=1.6, ls=":")
        if eta_lo < eta_hi:
            _, y_lo = sim.curve(mode, bw_proj, "zero_copy", eta_lo)
            ax.fill_between(f, y_hi, y_lo, color=c, alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("fraction of KV cache offloaded")
    ax.set_ylabel("ms per generated token")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=COLORS[m], marker="o", ls="", label=m) for m in ("ordinary", "speculative")]
    handles += [
        Line2D([], [], color="0.3", lw=1.2, label="copy, PCIe (model)"),
        Line2D([], [], color="0.3", lw=1.6, ls="--", label="copy, GH200 ratio"),
        Line2D([], [], color="0.3", lw=1.6, ls=":", label=f"zero-copy, GH200 ratio, eta={eta_hi:g}"),
        Patch(facecolor="0.3", alpha=0.15, label=f"zero-copy, eta {eta_lo:g}..{eta_hi:g}"),
        Patch(facecolor="0.6", alpha=0.35, label=f"baseline (+{100 * tol:.0f}%)"),
    ]
    ax.legend(handles=handles, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, frameon=False, handlelength=1.8, columnspacing=1.0)
    ax.text(0.01, 0.99, f"c_attn: {attn_label}", transform=ax.transAxes, fontsize=6, va="top", color="0.35")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_offload_budget_zc.png"), dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["results/midterm_8k.jsonl"])
    p.add_argument("--linkbench", default="results/linkbench_*.csv")
    p.add_argument("--layer-times", default=None, help="measure_layers.py output for the same split")
    p.add_argument("--placeholder-attn", action="store_true",
                   help="no layer times yet: use the HBM-roofline PLACEHOLDER for c_attn (labelled)")
    p.add_argument("--c2c-gbps", type=float, default=415.7)
    p.add_argument("--gh200-hbm-gbps", type=float, default=4000.0)
    p.add_argument("--local-hbm-gbps", type=float, default=864.0, help="L40S memory bandwidth")
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--tolerance", type=float, default=0.05)
    p.add_argument("--etas", default="1.0,0.75,0.5", help=ETA_NOTE)
    p.add_argument("--attn-scales", default="1.0,0.5", help="multiplies measured c_attn (sensitivity)")
    p.add_argument("--batch-sizes", default="1,8", help="B for the staging-memory rows")
    p.add_argument("--out", default="figs_zc")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    etas = [float(x) for x in args.etas.split(",")]
    scales = [float(x) for x in args.attn_scales.split(",")]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]

    df = load_runs(args.runs)
    hbm = df[df.arm == "all_gpu"]
    if set(hbm["mode"]) != {"ordinary", "speculative"}:
        raise SystemExit("need all-GPU (hbm) runs at block sizes 1 and 16")
    b = int(df.kv_bytes_per_token.iloc[0])
    _, bw_pcie = link_bandwidth(args.linkbench)
    bw_proj = args.c2c_gbps / args.gh200_hbm_gbps * args.local_hbm_gbps

    if args.layer_times:
        table = load_layer_times(args.layer_times, df)
        attn_label = f"measured ({os.path.basename(args.layer_times)})"

        def c_attn_of(mode, pi, n_ctx):
            return table[(mode, pi)]
    elif args.placeholder_attn:
        attn_label = f"PLACEHOLDER: HBM roofline at {args.local_hbm_gbps:.0f} GB/s (lower bound; conservative for zero-copy)"

        def c_attn_of(mode, pi, n_ctx):
            return placeholder_attn(n_ctx, b, args.local_hbm_gbps)
    else:
        raise SystemExit("give --layer-times <measure_layers.py output> or --placeholder-attn")

    sims = {s: Simulator(df, b, args.slots, c_attn_of, attn_scale=s) for s in scales}
    sim = sims[scales[0]]
    meas = measured_curves(df)
    baseline = float(hbm[hbm["mode"] == "ordinary"].tpot_ms.mean())
    limit = (1 + args.tolerance) * baseline
    fig_budget_zc(meas, sim, bw_pcie, bw_proj, baseline, args.tolerance, etas, args.out, attn_label)

    # regression of the copy branch against the measured configurations (same as analyze.py)
    errs = []
    for mode, m in meas.items():
        for _, r in m.iterrows():
            errs.append(abs(sim.tpot(mode, int(r.R), bw_pcie, "copy") - r.t) / r.t)
    reg = dict(mean_pct=100 * float(np.mean(errs)), max_pct=100 * float(np.max(errs)), n=len(errs))

    def summarize(s, bw, branch, eta):
        (f, yo), (_, ys) = s.curve("ordinary", bw, branch, eta), s.curve("speculative", bw, branch, eta)
        return dict(bo=budget(f, yo, limit), bs=budget(f, ys, limit), x=crossover(f, ys, yo),
                    full_o=float(yo[-1]), full_s=float(ys[-1]))

    res = {
        "copy_pcie": summarize(sim, bw_pcie, "copy", 1.0),
        "copy_gh200": summarize(sim, bw_proj, "copy", 1.0),
        "zero_copy_pcie_unvalidated": summarize(sim, bw_pcie, "zero_copy", etas[0]),
    }
    grid = []
    for s in scales:
        for eta in etas:
            grid.append(dict(attn_scale=s, eta=eta, **summarize(sims[s], bw_proj, "zero_copy", eta)))
    mo, ms_ = meas["ordinary"], meas["speculative"]
    meas_bo = budget(mo.f.values, mo.t.values, limit)
    meas_bs = budget(ms_.f.values, ms_.t.values, limit)
    pair = mo.merge(ms_, on="R", suffixes=("_o", "_s")).assign(f=lambda d: (d.f_o + d.f_s) / 2).sort_values("f")
    meas_x = crossover(pair.f.values, pair.t_s.values, pair.t_o.values)

    TN = float(hbm[hbm["mode"] == "ordinary"].step_ms.mean())
    TS = float(hbm[hbm["mode"] == "speculative"].step_ms.mean())
    tau = float(hbm[hbm["mode"] == "speculative"].tau.mean())
    nbar = float(df.n_ctx.mean())
    t_pcie, t_proj = sim.fetch_ms(nbar, bw_pcie), sim.fetch_ms(nbar, bw_proj)
    share = {m: sim.attn_share(m) for m in ("ordinary", "speculative")}

    def fb(x):
        return "none" if x is None else f"{x:.2f}"

    def fx(x):
        return "never" if x is None else f"{x:.2f}"

    zc = {g["eta"]: g for g in grid if g["attn_scale"] == scales[0]}
    cols = ["PCIe measured (copy)", "GH200 ratio, copy (model)"] + [f"GH200 ratio, zero-copy eta={e:g}" for e in etas]
    lines = [
        "## Table 2, extended with zero-copy\n",
        f"c_attn source: {attn_label}. {ETA_NOTE}.\n",
        "| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols),
        "| Link bandwidth (GB/s) | " + " | ".join([f"{bw_pcie:.1f}", f"{bw_proj:.1f}"] + [f"{bw_proj:.1f} x {e:g}" for e in etas]) + " |",
        f"| KV per sequence (GB) | " + " | ".join([f"{nbar * b / 1e9:.2f}"] * len(cols)) + " |",
        "| Fetch time per layer (ms) | " + " | ".join([f"{t_pcie:.2f}", f"{t_proj:.2f}"] + [f"{t_proj / e:.2f}" for e in etas]) + " |",
        f"| Ordinary step T_N (ms) | {TN:.1f} | " + " | ".join(["same"] * (len(cols) - 1)) + " |",
        f"| Speculative step T_S (ms) | {TS:.1f} | " + " | ".join(["same"] * (len(cols) - 1)) + " |",
        f"| Tokens per step tau | {tau:.2f} | " + " | ".join(["same"] * (len(cols) - 1)) + " |",
        "| Attention share of layer time, ordinary / speculative | "
        + " | ".join([f"{100 * share['ordinary']:.0f}% / {100 * share['speculative']:.0f}%"] * len(cols)) + " |",
        "| Offload budget, ordinary | " + " | ".join([fb(meas_bo), fb(res["copy_gh200"]["bo"])] + [fb(zc[e]["bo"]) for e in etas]) + " |",
        "| Offload budget, speculative | " + " | ".join([fb(meas_bs), fb(res["copy_gh200"]["bs"])] + [fb(zc[e]["bs"]) for e in etas]) + " |",
        "| Speculative beats ordinary above | " + " | ".join([fx(meas_x), fx(res["copy_gh200"]["x"])] + [fx(zc[e]["x"]) for e in etas]) + " |",
        "| ms/token at full offload, ordinary | " + " | ".join([f"{mo.t.values[-1]:.1f}", f"{res['copy_gh200']['full_o']:.1f}"] + [f"{zc[e]['full_o']:.1f}" for e in etas]) + " |",
        "| ms/token at full offload, speculative | " + " | ".join([f"{ms_.t.values[-1]:.1f}", f"{res['copy_gh200']['full_s']:.1f}"] + [f"{zc[e]['full_s']:.1f}" for e in etas]) + " |",
    ]
    for B in batch_sizes:
        cp = staging_bytes("copy", B, nbar, b, args.slots) / 2**20
        lines.append(f"| Staging GPU memory, B={B} (MiB) | " + " | ".join([f"{cp:.0f}", f"{cp:.0f}"] + ["0"] * len(etas)) + " |")
    lines += [
        "",
        f"(Budget = largest offloaded fraction staying within {100 * args.tolerance:.0f}% of ordinary decoding "
        f"with nothing offloaded, {baseline:.1f} ms/token; 'none' = already above that with nothing offloaded. "
        f"Staging memory = {args.slots} slots x B sequences x one layer of KV at the mean context ({nbar:.0f} tokens).)",
        "",
        "## Sensitivity: zero-copy at the GH200 ratio (eta x attention scale)\n",
        f"{ETA_NOTE}. attn_scale multiplies c_attn (0.5 guards against an inflated attention path).\n",
        "| attn_scale | eta | budget ordinary | budget speculative | spec beats ord above | full-offload ms/token ord | spec | vs copy GH200 ord | spec |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    cg = res["copy_gh200"]
    for g in grid:
        lines.append(f"| {g['attn_scale']:g} | {g['eta']:g} | {fb(g['bo'])} | {fb(g['bs'])} | {fx(g['x'])} | "
                     f"{g['full_o']:.1f} | {g['full_s']:.1f} | {g['full_o'] - cg['full_o']:+.1f} | {g['full_s'] - cg['full_s']:+.1f} |")
    zp = res["zero_copy_pcie_unvalidated"]
    lines += [
        "",
        "## Zero-copy on PCIe (UNVALIDATED)\n",
        f"No in-kernel host-read measurement exists on PCIe; eta={etas[0]:g} assumed. Budget ordinary {fb(zp['bo'])}, "
        f"speculative {fb(zp['bs'])}; full-offload {zp['full_o']:.1f} / {zp['full_s']:.1f} ms/token.",
        "",
        "## Checks\n",
        f"- Copy branch vs measured: mean |error| {reg['mean_pct']:.1f}%, max {reg['max_pct']:.1f}% over {reg['n']} configurations",
        f"- Copy budgets at GH200 ratio: ordinary {fb(cg['bo'])}, speculative {fb(cg['bs'])}; on PCIe (model): "
        f"ordinary {fb(res['copy_pcie']['bo'])}, speculative {fb(res['copy_pcie']['bs'])}",
        f"- (mode, prompt, layer) samples with c_attn > T/L, clamped to T/L: {len(sim.clamped)} of "
        f"{sum(len(v) for v in sim.prompts.values()) * LAYERS}",
        f"- Prompts: {df.prompt_idx.nunique()}, mean context while decoding {nbar:.0f} tokens",
        "",
    ]
    text = "\n".join(lines)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write(text)
    with open(os.path.join(args.out, "zc_results.json"), "w") as f:
        json.dump(dict(bw_pcie=bw_pcie, bw_proj=bw_proj, baseline=baseline, limit=limit, attn_label=attn_label,
                       eta_note=ETA_NOTE, attn_share=share, regression=reg, measured=dict(bo=meas_bo, bs=meas_bs, x=meas_x),
                       **res, zero_copy_gh200_grid=grid), f, indent=1)
    print(text)
    return res, grid


if __name__ == "__main__":
    main()
