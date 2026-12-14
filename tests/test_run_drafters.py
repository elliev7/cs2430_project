"""Tests for run_drafters.py (no GPU, no SGLang). Run: python -m pytest tests/test_run_drafters.py"""

import pytest

from experiments import run_drafters as rd


def test_summarize_speculative():
    meta = {"completion_tokens": 256, "spec_verify_ct": 100}
    row = rd.summarize_request(meta, total_ms=5100.0, prefill_ms=100.0, speculative=True)
    assert row["tau"] == pytest.approx(2.56)
    assert row["decode_ms"] == pytest.approx(5000.0)
    assert row["step_ms"] == pytest.approx(50.0)
    assert row["tpot_ms"] == pytest.approx(5000.0 / 256)


def test_summarize_no_drafter_is_one_token_per_step():
    row = rd.summarize_request({"completion_tokens": 256}, total_ms=10340.0, prefill_ms=100.0, speculative=False)
    assert row["tau"] == 1
    assert row["step_ms"] == pytest.approx(row["tpot_ms"])


def test_missing_step_field_fails_loudly():
    with pytest.raises(KeyError, match="spec_verify_ct"):
        rd.summarize_request({"completion_tokens": 10, "e2e_latency": 1.0}, 100.0, 10.0, speculative=True)


def test_engine_kwargs_eagle3():
    kw = rd.engine_kwargs("eagle3", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    assert kw["speculative_algorithm"] == "EAGLE3"
    assert kw["speculative_eagle_topk"] == 1
    assert kw["disable_radix_cache"] is True


def test_engine_kwargs_none_has_no_speculation():
    kw = rd.engine_kwargs("none", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    assert not any(k.startswith("speculative_") for k in kw)


def test_dspine_needs_a_checkpoint():
    with pytest.raises(ValueError, match="--draft-model"):
        rd.engine_kwargs("dspine", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    kw = rd.engine_kwargs("dspine", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8,
                          draft_model="some/dspine-ckpt", algorithm="MY_ALGO")
    assert kw["speculative_draft_model_path"] == "some/dspine-ckpt"
    assert kw["speculative_algorithm"] == "MY_ALGO"


def test_engine_args_and_labels():
    assert rd.parse_engine_args(["cuda_graph_max_bs=4", "attention_backend=fa3"]) == \
        {"cuda_graph_max_bs": 4, "attention_backend": "fa3"}
    with pytest.raises(ValueError):
        rd.parse_engine_args(["oops"])
    assert rd.context_label("speed:throughput_16k") == "16k"
