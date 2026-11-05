"""
fig_zc_extra.py -- two figures that show the zero-copy mechanism, from the saved inputs (no GPU).

  python fig_zc_extra.py --out figs_zc

fig_layer_attn.png   per-layer attention time (mean over the six prompts, min..max band) for
                     ordinary and speculative steps, with the in-place read time per layer at
                     the GH200 ratio for eta = 1, 0.75, 0.5 as horizontal lines. A layer hides
                     its read in zero-copy iff its attention time is above the line.
fig_eta_sweep.png    per-token time at full offload vs eta (continuous), zero-copy against the
                     copy branch at the GH200 ratio; the marker is eta* = t / mean c_attn, the
                     point below which zero-copy starts paying for the read.
Panels: 8K and 16K. Prints eta* and the per-layer hide fractions for the report text.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import COLORS, LAYERS, link_bandwidth, load_runs  # noqa: E402
from simulate import ETA_NOTE, Simulator, load_layer_times  # noqa: E402

SPLITS = {"8k": "results/midterm_8k.jsonl", "16k": "results/midterm_16k.jsonl"}
ETAS = (1.0, 0.75, 0.5)


def build(split, runs, linkbench, c2c, gh200_hbm, local_hbm, slots):
    df = load_runs([runs])
    b = int(df.kv_bytes_per_token.iloc[0])
    _, bw_pcie = link_bandwidth(linkbench)
    bw_proj = c2c / gh200_hbm * local_hbm
    lt_path = f"results/layer_times_{split}.jsonl"
    table = load_layer_times(lt_path, df)
    sim = Simulator(df, b, slots, lambda m, pi, n: table[(m, pi)])
    lt = pd.read_json(lt_path, lines=True)
    lt["mode"] = np.where(lt.block_size == 1, "ordinary", "speculative")
    t = sim.fetch_ms(float(df.n_ctx.mean()), bw_proj)
    return dict(df=df, sim=sim, lt=lt, t=t, bw_proj=bw_proj, b=b)


def fig_layer_attn(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=False)
    stats = {}
    for ax, (split, d) in zip(axes, data.items()):
        for mode in ("ordinary", "speculative"):
            g = d["lt"][d["lt"]["mode"] == mode].groupby("layer").c_attn_ms
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.plot(m.index, m.values, color=COLORS[mode], lw=1.6, label=mode)
            ax.fill_between(m.index, lo.values, hi.values, color=COLORS[mode], alpha=0.18, lw=0)
            for eta in ETAS:
                stats[(split, mode, eta)] = float(np.mean(d["lt"][d["lt"]["mode"] == mode].c_attn_ms >= d["t"] / eta))
        for eta, ls in zip(ETAS, (":", "--", "-.")):
            ax.axhline(d["t"] / eta, color="0.35", lw=1.0, ls=ls, label=f"read per layer, eta={eta:g}")
        ax.set_title(f"{split.upper()} context", fontsize=10)
        ax.set_xlabel("decoder layer")
        ax.set_xlim(-0.5, LAYERS - 0.5)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("attention time per layer (ms)")
    axes[1].legend(fontsize=7, loc="upper left", frameon=False, ncol=1)
    fig.suptitle("Attention time per layer (L40S, mean over 6 prompts, band = min..max) vs "
                 "in-place read time at the GH200 ratio", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_layer_attn.png"), dpi=250)
    plt.close(fig)
    return stats


def fig_eta_sweep(data, out):
    etas = np.linspace(0.25, 1.0, 76)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    eta_star = {}
    for ax, (split, d) in zip(axes, data.items()):
        sim, t = d["sim"], d["t"]
        for mode in ("ordinary", "speculative"):
            c = COLORS[mode]
            y = [sim.tpot(mode, 0, d["bw_proj"], "zero_copy", e) for e in etas]
            ax.plot(etas, y, color=c, lw=1.8, label=f"{mode}, zero-copy")
            ax.axhline(sim.tpot(mode, 0, d["bw_proj"], "copy"), color=c, lw=1.4, ls="--",
                       label=f"{mode}, copy")
            mean_attn = float(np.mean([np.mean(sim.c_attn(mode, pi, n)) for pi, T, tau, n in sim.prompts[mode]]))
            es = t / mean_attn
            eta_star[(split, mode)] = es
            if 0.25 <= es <= 1.0:
                ax.plot([es], [sim.tpot(mode, 0, d["bw_proj"], "zero_copy", es)], marker="v", color=c, ms=7)
                ax.annotate(f"eta*={es:.2f}", (es, sim.tpot(mode, 0, d["bw_proj"], "zero_copy", es)),
                            textcoords="offset points", xytext=(6, 8), fontsize=7, color=c)
        ax.set_title(f"{split.upper()} context, everything offloaded", fontsize=10)
        ax.set_xlabel("eta (assumed in-kernel fraction of link bandwidth)")
        ax.set_xlim(0.25, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ms per generated token")
    axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("Per-token time at full offload vs eta, GH200 ratio (marker: eta* where zero-copy "
                 "stops hiding the read)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_eta_sweep.png"), dpi=250)
    plt.close(fig)
    return eta_star


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--linkbench", default="results/linkbench_*.csv")
    p.add_argument("--c2c-gbps", type=float, default=415.7)
    p.add_argument("--gh200-hbm-gbps", type=float, default=4000.0)
    p.add_argument("--local-hbm-gbps", type=float, default=864.0)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--out", default="figs_zc")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = {s: build(s, r, args.linkbench, args.c2c_gbps, args.gh200_hbm_gbps, args.local_hbm_gbps, args.slots)
            for s, r in SPLITS.items()}
    hide = fig_layer_attn(data, args.out)
    eta_star = fig_eta_sweep(data, args.out)
    lines = [f"# Numbers for the text ({ETA_NOTE})", ""]
    for split, d in data.items():
        lines.append(f"## {split}: read per layer at GH200 ratio t = {d['t']:.2f} ms")
        for mode in ("ordinary", "speculative"):
            lines.append(f"- {mode}: eta* = t / mean c_attn = {eta_star[(split, mode)]:.2f}; "
                         "fraction of (prompt, layer) samples whose attention hides the read at eta 1 / 0.75 / 0.5: "
                         + " / ".join(f"{100 * hide[(split, mode, e)]:.0f}%" for e in ETAS))
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "extra_numbers.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
