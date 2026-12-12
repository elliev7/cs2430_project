"""summarize_followups.py -- tables for the GH200 follow-up runs -> results/followups_summary.md"""
import glob
import json
import os

import pandas as pd

from kvoffload.arms import canonical

OUT = "results/followups_summary.md"
parts = ["# GH200 follow-up runs\n"]


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    df = pd.concat([pd.read_json(f, lines=True).assign(file=os.path.basename(f)) for f in files], ignore_index=True)
    if "arm" in df:
        df["arm"] = df["arm"].map(canonical)
    return df


runs = load("results/zc_*.jsonl")
ev = load("results/evict_*.jsonl")
for name, df in (("Zero-copy vs copy pipeline vs HBM", runs), ("Eviction policy v1 (resident set, tail window)", ev)):
    if df is None:
        continue
    for c in ("resident_layers", "resident_mode", "tail_keep", "zc_read_mb_per_step", "kv_gpu_bytes", "staging_slot_bytes"):
        if c not in df:
            df[c] = None
    df["R"] = df["resident_layers"].fillna(36).astype(int)
    df["mode"] = df["resident_mode"].fillna("-")
    df["tail"] = df["tail_keep"].fillna(0).astype(int)
    df["split"] = df["split_attn"].fillna(False).astype(int) if "split_attn" in df else 0
    df["tau"] = df["mean_accept"].fillna(1.0)
    df["step_ms"] = df["tpot_ms"] * df["tau"]
    df["hbm_kv_mb"] = (df["kv_gpu_bytes"].fillna(0) + df["staging_slot_bytes"].fillna(0)) / 1e6
    g = df.groupby(["file", "block_size", "arm", "R", "mode", "tail", "split"]).agg(
        n=("tpot_ms", "size"), tpot_ms=("tpot_ms", "mean"), step_ms=("step_ms", "mean"), tau=("tau", "mean"),
        tok_s=("tok_per_s", "mean"), link_mb_step=("h2d_mb_per_step", "mean"), peak_gib=("peak_gpu_gib", "mean"),
        hbm_kv_mb=("hbm_kv_mb", "mean"), match=("matches_hbm", lambda s: f"{int(s.fillna(False).sum())}/{int(s.notna().sum())}"),
    ).reset_index()
    parts.append(f"## {name}\n\n" + g.round(2).to_markdown(index=False) + "\n")

prof = load("results/profile_*.jsonl")
if prof is not None:
    cols = [c for c in ["dataset", "arm", "resident_layers", "block_size", "tpot_ms_clean", "step_ms_profiled", "gpu_ms_per_step",
            "memcpy_ms_per_step", "cmdbuf_full_ms_per_step", "cpu_aten_ms_per_step", "gpu_busy_frac", "launches_per_step",
            "cudaMalloc_per_step", "cudaFree_per_step", "cudaStreamSynchronize_per_step"] if c in prof]
    parts.append("## Step profile (torch.profiler, decode steps only)\n\n" + prof[cols].round(3).to_markdown(index=False) + "\n")
    for _, r in prof.iterrows():
        parts.append(f"<details><summary>top kernels: {r['arm']} R={r['resident_layers']} bs={r['block_size']}</summary>\n\n"
                     + "\n".join(f"- {ms:.3f} ms/step x{cnt:.1f} `{n}`" for n, ms, cnt in r["top_kernels"][:8]) + "\n\n</details>\n")

lt = load("results/layer_times_*.jsonl")
if lt is not None:
    g = lt.groupby(["dataset", "block_size"]).agg(c_attn_ms=("c_attn_ms", "mean"), c_other_ms=("c_other_ms", "mean"),
                                                   step_ms=("step_ms", "mean"), sum_layers_ms=("sum_layers_ms", "mean"),
                                                   tau=("mean_accept", "mean")).reset_index()
    g["attn_share_of_layer"] = g["c_attn_ms"] / (g["c_attn_ms"] + g["c_other_ms"])
    parts.append("## Per-layer GPU time (measure_layers.py, mean over layers and prompts)\n\n" + g.round(3).to_markdown(index=False) + "\n")

for f in sorted(glob.glob("results/sm_read_*.csv")):
    parts.append(f"## {os.path.basename(f)}\n\n" + pd.read_csv(f).round(2).to_markdown(index=False) + "\n")

open(OUT, "w").write("\n".join(parts))
print("wrote", OUT)
