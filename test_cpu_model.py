"""Tests for cpu_model.py (no GPU). Run: python -m pytest test_cpu_model.py"""

import os

import pytest

import analyze
import cpu_model as cm

GH = "/Users/wencysuo/code/kvplace/results/gh200/results"


def test_pipeline_step_unchanged():
    # GPU-bound L40S-style numbers: 13.5 GB/s link, 36 layers, T=34.6 -> fetch exposed
    assert analyze.pipeline_step(34.6, 36, 5.0) == 34.6
    assert analyze.pipeline_step(34.6, 0, 5.0) > 34.6


@pytest.mark.skipif(not os.path.isdir(GH), reason="GH200 results not on this machine")
def test_fit_reproduces_gh200_sweep():
    df = __import__("pandas").concat([cm.load(f"{GH}/sweep_{c}.jsonl") for c in ("8k", "16k")], ignore_index=True)
    _, bw = analyze.link_bandwidth(f"{GH}/linkbench_NVIDIA_GH200_480GB.csv")
    b = int(df.kv_bytes_per_token.iloc[0])
    cm.fit.bw, cm.fit.b = bw, b
    cpu = cm.fit(f"{GH}/profile_16k.jsonl", df)
    assert 0 < cpu.a < 1 and cpu.u > 0
    ev = cm.evaluate(df, cpu, bw, b)
    assert ev.new_err.abs().mean() < 3.0  # in-sample
    assert ev.old_err.abs().mean() > 30.0  # the GPU-bound model it replaces
