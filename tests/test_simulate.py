"""Unit and regression tests for simulate.py (no GPU). Run: python -m pytest tests/test_simulate.py"""

import glob
import json
import os

import numpy as np
import pytest

from analysis import analyze
from analysis import simulate as sm

L = sm.LAYERS
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# reference values from the L40S runs (tables.md): 8K / 16K
REF = {
    "8k": dict(TN=34.9, TS=62.9, tau=2.52, kv_gb=1.18, t_gh200=0.36),
    "16k": dict(TN=34.6, TS=91.6, tau=1.90, kv_gb=2.40, t_gh200=0.74),
}
BW_PCIE, BW_GH200 = 13.5, 89.8


def _rng_attn(T, seed=0):
    return np.random.default_rng(seed).uniform(0.0, T / L, size=L)


def test_copy_branch_is_analyze_unchanged():
    assert sm.copy_step is analyze.pipeline_step


def test_fetch_time_matches_reference():
    for k, r in REF.items():
        t = r["kv_gb"] * 1e9 / L / (BW_GH200 * 1e9) * 1e3
        assert t == pytest.approx(r["t_gh200"], abs=0.01)


@pytest.mark.parametrize("k", REF)
def test_zero_copy_no_offload_equals_all_gpu(k):
    T = REF[k]["TN"]
    assert sm.zero_copy_step(T, L, 5.0, _rng_attn(T), eta=0.5) == pytest.approx(T)


@pytest.mark.parametrize("k", REF)
def test_zero_copy_free_link_equals_all_gpu(k):
    T = REF[k]["TS"]
    for R in (0, 9, 18):
        assert sm.zero_copy_step(T, R, 1e-12, _rng_attn(T), eta=1.0) == pytest.approx(T, rel=1e-9)


def test_zero_copy_no_attention_layer_costs_other_plus_fetch():
    T, t, eta = 36.0, 0.74, 0.75
    c = T / L
    one_off = sm.zero_copy_step(T, L - 1, t, np.zeros(L), eta)
    assert one_off == pytest.approx((L - 1) * c + c + t / eta)  # c_other = c when c_attn = 0


def test_zero_copy_attention_hides_fetch_when_larger():
    T, t = 36.0, 0.5
    c = T / L
    c_attn = np.full(L, 0.8)  # > t/eta for eta = 1
    assert sm.zero_copy_step(T, 0, t, c_attn, 1.0) == pytest.approx(T)  # fully hidden
    assert sm.zero_copy_step(T, 0, t, c_attn, 0.5) == pytest.approx(L * (c - 0.8 + 1.0))


def test_zero_copy_rejects_bad_inputs():
    with pytest.raises(ValueError):
        sm.zero_copy_step(36.0, 0, 0.5, np.zeros(L - 1), 1.0)
    with pytest.raises(ValueError):
        sm.zero_copy_step(36.0, 0, 0.5, np.zeros(L), 0.0)


@pytest.mark.parametrize("branch", sm.BRANCHES)
@pytest.mark.parametrize("k", REF)
@pytest.mark.parametrize("bw", [BW_PCIE, BW_GH200])
def test_per_token_time_non_decreasing_in_f(branch, k, bw):
    r = REF[k]
    for T, tau in ((r["TN"], 1.0), (r["TS"], r["tau"])):
        t = r["kv_gb"] * 1e9 / L / (bw * 1e9) * 1e3
        a = _rng_attn(T)
        ys = []
        for R in range(L, -1, -1):  # f increasing
            s = sm.copy_step(T, R, t, 2) if branch == "copy" else sm.zero_copy_step(T, R, t, a, 0.75)
            ys.append(s / tau)
        assert all(y1 >= y0 - 1e-9 for y0, y1 in zip(ys, ys[1:]))


def test_staging_bytes():
    n, b = 16268, 147456
    one_layer = n * b / L
    assert sm.staging_bytes("copy", 1, n, b) == pytest.approx(2 * one_layer)
    assert sm.staging_bytes("copy", 8, n, b) == pytest.approx(16 * one_layer)
    assert sm.staging_bytes("zero_copy", 8, n, b) == 0.0
    with pytest.raises(ValueError):
        sm.staging_bytes("dma", 1, n, b)


def test_placeholder_attn_is_hbm_roofline():
    a = sm.placeholder_attn(16268, 147456, 864.0)
    assert a.shape == (L,)
    assert a[0] == pytest.approx(16268 * 147456 / L / 864e9 * 1e3)


# ---------------------------------------------------------------- regression on saved inputs
@pytest.mark.parametrize("split,mean_limit", [("8k", 3.2), ("16k", 1.3)])
def test_copy_branch_regression(split, mean_limit):
    runs = os.path.join(HERE, "results", "l40s", f"midterm_{split}.jsonl")
    lb = os.path.join(HERE, "results", "l40s", "linkbench_*.csv")
    if not os.path.exists(runs) or not glob.glob(lb):
        pytest.skip("saved L40S inputs not present")
    df = analyze.load_runs([runs])
    _, bw = analyze.link_bandwidth(lb)
    b = int(df.kv_bytes_per_token.iloc[0])
    sim = sm.Simulator(df, b, 2, lambda m, pi, n: sm.placeholder_attn(n, b, 864.0))
    meas = analyze.measured_curves(df)
    errs = [abs(sim.tpot(mode, int(r.R), bw, "copy") - r.t) / r.t
            for mode, m in meas.items() for _, r in m.iterrows()]
    assert len(errs) == 12
    assert 100 * np.mean(errs) <= mean_limit + 0.05  # previously reported mean error, same model


def test_measured_layer_times_path_end_to_end(tmp_path):
    """A layer_times file in measure_layers.py's schema drives the whole simulator."""
    runs = os.path.join(HERE, "results", "l40s", "midterm_16k.jsonl")
    lb = os.path.join(HERE, "results", "l40s", "linkbench_*.csv")
    if not os.path.exists(runs) or not glob.glob(lb):
        pytest.skip("saved L40S inputs not present")
    df = analyze.load_runs([runs])
    hbm = df[df.arm == "all_gpu"]
    lt = tmp_path / "layer_times_16k.jsonl"
    rng = np.random.default_rng(1)
    with open(lt, "w") as f:
        for r in hbm.itertuples():
            c = r.step_ms / L
            for layer in range(L):
                attn = float(rng.uniform(0.3, 0.9) * c)
                f.write(json.dumps(dict(dataset=r.dataset, prompt_idx=int(r.prompt_idx),
                                        prompt_tokens=int(r.prompt_tokens), block_size=int(r.block_size),
                                        layer=layer, c_attn_ms=attn, c_other_ms=c - attn, c_layer_ms=c,
                                        n_steps=100)) + "\n")
    out = tmp_path / "figs"
    res, grid = sm.main(["--runs", runs, "--linkbench", lb, "--layer-times", str(lt), "--out", str(out)])
    assert (out / "fig_offload_budget_zc.png").exists() and (out / "tables.md").exists()
    assert "measured" in (out / "tables.md").read_text() and "PLACEHOLDER" not in (out / "tables.md").read_text()
    assert len(grid) == 6 and all(g["full_o"] >= 0 for g in grid)
    # a prompt-length mismatch is refused
    bad = tmp_path / "bad.jsonl"
    bad.write_text(lt.read_text().replace(f'"prompt_tokens": {int(hbm.prompt_tokens.iloc[0])}', '"prompt_tokens": 1'))
    with pytest.raises(SystemExit):
        sm.load_layer_times(str(bad), df)


def test_simulator_zero_copy_matches_all_gpu_at_f0():
    runs = os.path.join(HERE, "results", "l40s", "midterm_16k.jsonl")
    if not os.path.exists(runs):
        pytest.skip("saved L40S inputs not present")
    df = analyze.load_runs([runs])
    b = int(df.kv_bytes_per_token.iloc[0])
    sim = sm.Simulator(df, b, 2, lambda m, pi, n: sm.placeholder_attn(n, b, 864.0))
    for mode in ("ordinary", "speculative"):
        assert sim.tpot(mode, L, BW_GH200, "zero_copy", 0.5) == pytest.approx(sim.tpot(mode, L, BW_GH200, "copy"))
