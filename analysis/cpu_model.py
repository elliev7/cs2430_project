"""
cpu_model.py -- CPU-side per-step term for the pipeline model (GH200 fit; L40S path untouched).

  python -m analysis.cpu_model --results RESULTS_DIR [--out cpu_fit_gh200.md]

Why: analyze.pipeline_step assumes the step is GPU-bound (layer time c = T/L, fetch hidden behind
GPU compute). On the GH200 the step is CPU-bound (ordinary decode: 10 ms of GPU kernels inside a
40 ms step), so the model mis-predicts it. This adds, on top of the unchanged pipeline_step:

  1. all-resident step   T_res(mode) = a * G_mode + u * N_mode
       G = GPU kernel ms/step, N = kernel launches/step (both from profile_16k.jsonl, copy_prefetch R=36);
       u = CPU dispatch ms per launch, a = fraction of GPU time not overlapped with dispatch.
       Fit by least squares to the measured copy_prefetch R=36 steps (sweep_8k + sweep_16k).
  2. offloaded layers    step = pipeline_step(T_res, R, t_fetch) + delta_mode * (L - R) + pi_mode * [R == 0]
       delta = CPU cost per offloaded layer (memcpy launch + event wait), pi = extra cost when no
       layer is resident (no run-ahead slack). pi is empirical: measured ordinary R=0 is far above
       a linear-in-layers trend and we have no profile that explains it. Fit per mode by least
       squares on the copy_prefetch R<36 sweep steps (residual after the unchanged pipeline).
  3. stock hbm arm       step = T_res + eta_mode  (DynamicCache CPU overhead; GPU kernels are
       identical to copy_prefetch R=36 in the profile, so the gap is CPU). Fit as the mean gap.

Identifiability: a and u are exactly determined, not fitted in a statistical sense. G and N come
from the single 16k profile, so the 8k and 16k contexts give 2 equations in 2 unknowns (zero
degrees of freedom). a = 0.12 has no physical reading; do not interpret it. The model cannot
predict GPU-time reductions (T1, CUDA graphs, fewer kernels) or how the step scales with context
(G, N are fixed at their 16k values).

Pipeline fetch time t uses the measured link bandwidth exactly as analyze.py does, so on a slow
link the original behaviour (fetch exposed beyond c) is retained. Per-prompt tau is an input, as
in analyze.py. Nothing here touches the L40S fit: analyze.Model/pipeline_step are not modified.
"""

import argparse
import os

import numpy as np
import pandas as pd

from analysis import analyze
from analysis.analyze import LAYERS, pipeline_step


def load(path):
    """Rows for arms all_gpu/copy_prefetch with the default copy pipeline (tail 64, resident-first)."""
    df = analyze.load_runs([path])
    d = pd.read_json(path, lines=True)
    d["arm"] = d["arm"].map(analyze.canonical)
    d = d[d.arm.isin(["all_gpu", "copy_prefetch"])].reset_index(drop=True)
    df = df.reset_index(drop=True)
    df["tail_keep"] = d["tail_keep"] if "tail_keep" in d else np.nan
    df["resident_mode"] = d["resident_mode"] if "resident_mode" in d else np.nan
    df["src"] = os.path.basename(path)
    return df


def split_variant(df):
    """(default-policy rows, non-default eviction rows)."""
    odd = (df.arm == "copy_prefetch") & ((df.tail_keep.fillna(64) != 64) | (df.resident_mode.astype(object).fillna("first") != "first"))
    return df[~odd], df[odd]


class CpuTerm:
    def __init__(self, G, N, a, u, delta, pi, eta):
        self.G, self.N, self.a, self.u = G, N, a, u
        self.delta, self.pi, self.eta = delta, pi, eta  # dicts keyed by mode

    def t_res(self, mode):
        return self.a * self.G[mode] + self.u * self.N[mode]

    def step(self, mode, arm, R, t_fetch):
        T = self.t_res(mode)
        if arm == "all_gpu":
            return T + self.eta[mode]
        n_off = LAYERS - R
        extra = self.delta[mode] * n_off + (self.pi[mode] if R == 0 else 0.0)
        return pipeline_step(T, R, t_fetch) + extra


def fit(profile_path, fit_df, bw, b):
    p = pd.read_json(profile_path, lines=True)
    p["arm"] = p["arm"].map(analyze.canonical)
    p = p[(p.arm == "copy_prefetch") & (p.resident_layers == LAYERS)]
    mode_of = lambda b: "ordinary" if b == 1 else "speculative"
    G = {mode_of(r.block_size): float(r.gpu_ms_per_step) for r in p.itertuples()}
    N = {mode_of(r.block_size): float(r.launches_per_step) for r in p.itertuples()}
    res = fit_df[(fit_df.arm == "copy_prefetch") & (fit_df.R == LAYERS)].groupby(["src", "mode"]).step_ms.mean().reset_index()
    A = np.array([[G[m], N[m]] for m in res["mode"]])
    (a, u), *_ = np.linalg.lstsq(A, res.step_ms.to_numpy(), rcond=None)
    cpu = CpuTerm(G, N, float(a), float(u), {}, {}, {})
    cpu.fit_t_res = res.assign(pred=A @ np.array([a, u]))
    for mode in ("ordinary", "speculative"):
        T = cpu.t_res(mode)
        rows = []  # (n_off, is_R0, residual after pipeline)
        for (R,), g in fit_df[(fit_df.arm == "copy_prefetch") & (fit_df["mode"] == mode) & (fit_df.R < LAYERS)].groupby(["R"]):
            base = np.mean([pipeline_step(T, int(R), fetch_ms(n, bw, b)) for n in g.n_ctx])
            rows.append((LAYERS - R, float(R == 0), g.step_ms.mean() - base))
        X = np.array([[r[0], r[1]] for r in rows])
        (d, pi), *_ = np.linalg.lstsq(X, np.array([r[2] for r in rows]), rcond=None)
        cpu.delta[mode], cpu.pi[mode] = float(d), float(pi)
        h = fit_df[(fit_df.arm == "all_gpu") & (fit_df["mode"] == mode)].step_ms.mean()
        cpu.eta[mode] = float(h - T)
    return cpu


def fetch_ms(n_ctx, bw_gbps, b):
    return n_ctx * b / LAYERS / (bw_gbps * 1e9) * 1e3


def evaluate(df, cpu, bw, b, tail_window=False, ref36=None):
    """Per (mode, arm, R): measured mean ms/token, old-model and new-model prediction and error."""
    old = analyze.Model(df, b, 2)
    out = []
    for (mode, arm, R), g in df.groupby(["mode", "arm", "R"]):
        meas = g.tpot_ms.mean()
        R_old = LAYERS if arm == "all_gpu" else int(R)
        o = old.tpot(mode, R_old, bw)
        n_pred = []
        for r in g.itertuples():
            n = r.n_ctx
            if tail_window and r.tail_keep == r.tail_keep:
                n = max(n - r.tail_keep, 0)
            n_pred.append(cpu.step(mode, arm, int(R), fetch_ms(n, bw, b)) / r.tau)
        nw = float(np.mean(n_pred))
        # old pipeline_step, reference step = sweep copy_prefetch R=36 (no new parameters)
        r36 = float(np.mean([pipeline_step(ref36[mode], R_old, fetch_ms(r.n_ctx, bw, b)) / r.tau
                             for r in g.itertuples()])) if ref36 else np.nan
        out.append(dict(mode=mode, arm=arm, R=int(R) if arm == "copy_prefetch" else None, n=len(g), meas=meas,
                        old=o, old_err=100 * (o - meas) / meas, new=nw, new_err=100 * (nw - meas) / meas,
                        ref36=r36, ref36_err=100 * (r36 - meas) / meas))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="dir with sweep_*.jsonl, profile_16k.jsonl, ...")
    ap.add_argument("--out", default="cpu_fit_gh200.md")
    args = ap.parse_args()
    R_ = args.results
    lb, bw = analyze.link_bandwidth(os.path.join(R_, "linkbench_NVIDIA_GH200_480GB.csv"))
    fit_df = pd.concat([load(os.path.join(R_, f"sweep_{c}.jsonl")) for c in ("8k", "16k")], ignore_index=True)
    b = int(fit_df.kv_bytes_per_token.iloc[0])
    cpu = fit(os.path.join(R_, "profile_16k.jsonl"), fit_df, bw, b)
    r36 = fit_df[(fit_df.arm == "copy_prefetch") & (fit_df.R == LAYERS)]
    ref36 = r36.groupby("mode").step_ms.mean().to_dict()  # mean sweep copy_prefetch R=36 step per mode

    L = ["# CPU-side cost term, GH200 fit\n",
         f"Link bandwidth used (GH200 pinned H2D under GEMM, analyze.link_bandwidth): {bw:.1f} GB/s\n",
         "## Fitted parameters\n",
         f"- u = {cpu.u * 1e3:.2f} us CPU dispatch per kernel launch; a = {cpu.a:.3f} (GPU time not overlapped)",
         f"- inputs from profile_16k (copy_prefetch R=36): GPU ms/step {cpu.G}, launches/step {cpu.N}",
         "- all-resident step T_res: " + ", ".join(f"{m} {cpu.t_res(m):.1f} ms" for m in cpu.G),
         "- delta per offloaded layer (ms): " + ", ".join(f"{m} {v:.3f}" for m, v in cpu.delta.items()),
         "- pi, extra when R=0 (ms): " + ", ".join(f"{m} {v:.1f}" for m, v in cpu.pi.items()),
         "- eta, stock hbm DynamicCache overhead (ms/step): " + ", ".join(f"{m} {v:.1f}" for m, v in cpu.eta.items()),
         "",
         "T_res fit vs measured copy_prefetch R=36 steps (ms):\n", cpu.fit_t_res.round(2).to_markdown(index=False), ""]
    sets = [("IN-SAMPLE (fit data)", ["sweep_8k", "sweep_16k"]),
            ("HELD-OUT, different prompts / contexts (copy_prefetch R=0,18 and all_gpu)", ["arms_8k", "arms_16k", "zc_8k", "zc_16k", "zc_32k"])]
    summary = []
    for title, names in sets:
        L.append(f"## {title}\n")
        for nm in names:
            df, _ = split_variant(load(os.path.join(R_, nm + ".jsonl")))
            ev = evaluate(df, cpu, bw, b, ref36=ref36)
            L += [f"### {nm}\n", ev.round(1).to_markdown(index=False), ""]
            ev["set"] = title
            summary.append(ev)
    df, odd = split_variant(load(os.path.join(R_, "evict_16k.jsonl")))
    odd = pd.concat([odd, df[df.arm == "all_gpu"]])
    ev = evaluate(odd, cpu, bw, b, tail_window=True, ref36=ref36)
    ev["set"] = "HELD-OUT, eviction variants (tail window bytes removed from fetch; 'last' layers not modelled)"
    L += ["## evict_16k variants (tail 2048/8192, R=18 resident-last)\n", ev.round(1).to_markdown(index=False), ""]
    summary.append(ev)
    s = pd.concat(summary)
    s["a_old"], s["a_ref36"], s["a_new"] = s.old_err.abs(), s.ref36_err.abs(), s.new_err.abs()
    s["set"] = s["set"].str.replace("IN-SAMPLE (fit data)", "FIT DATA (in-sample, not a validation)", regex=False)
    L += ["## Mean |error| %: old (all_gpu reference) vs ref36 vs new (CPU term), unweighted over rows\n",
          "- old = Ellie's unchanged model, reference step = hbm. ref36 = same model, reference step = mean sweep "
          "`copy_prefetch` R=36 per mode, no new parameters. new = CPU term.",
          "- Held-out `copy_prefetch`, old -> ref36 -> new is the honest decomposition: part of the gain comes from fixing "
          "the reference (all_gpu is 13-40 ms/step slower than copy_prefetch R=36 for CPU reasons), the rest from the CPU term.",
          "- The first block is FIT DATA: new is fitted to it, so its error is not a validation. Only held-out rows "
          "compare old vs new. The old 42.8% there is not the GH200 doc's 44.1%: that figure pools hbm rows with "
          "copy_prefetch R=36 (load_runs labels all_gpu as R=36), a different quantity.",
          "- Limits: a and u are exactly determined (G, N from the single 16k profile: 2 equations, 2 unknowns, "
          "zero degrees of freedom); a = 0.12 has no physical reading. The model cannot predict GPU-time "
          "reductions (T1, CUDA graphs) or how the step scales with context.",
          "",
          s.groupby("set")[["a_old", "a_ref36", "a_new"]].mean().round(1).to_markdown(), "",
          "By arm:\n", s.groupby(["set", "arm"])[["a_old", "a_ref36", "a_new"]].mean().round(1).to_markdown(), ""]
    text = "\n".join(L)
    open(args.out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
