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


def test_engine_kwargs_eagle3_chain():
    kw = rd.engine_kwargs("eagle3_chain4", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    assert kw["speculative_algorithm"] == "EAGLE3"
    assert kw["speculative_eagle_topk"] == 1
    assert kw["disable_radix_cache"] is True


def test_engine_kwargs_none_has_no_speculation():
    kw = rd.engine_kwargs("none", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    assert not any(k.startswith("speculative_") for k in kw)


def test_dspark_needs_a_checkpoint():
    with pytest.raises(ValueError, match="--draft-model"):
        rd.engine_kwargs("dspark", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    kw = rd.engine_kwargs("dspark", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8,
                          draft_model="some/dspark-ckpt", algorithm="MY_ALGO")
    assert kw["speculative_draft_model_path"] == "some/dspark-ckpt"
    assert kw["speculative_algorithm"] == "MY_ALGO"


def test_engine_args_and_labels():
    assert rd.parse_engine_args(["cuda_graph_max_bs=4", "attention_backend=fa3"]) == \
        {"cuda_graph_max_bs": 4, "attention_backend": "fa3"}
    with pytest.raises(ValueError):
        rd.parse_engine_args(["oops"])
    assert rd.context_label("speed:throughput_16k") == "16k"


def test_eagle3_tree_settings_and_override():
    kw = rd.engine_kwargs("eagle3_tree32", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8)
    assert (kw["speculative_num_steps"], kw["speculative_eagle_topk"], kw["speculative_num_draft_tokens"]) == (6, 10, 32)
    kw = rd.engine_kwargs("eagle3_tree16", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8,
                          extra=rd.parse_engine_args(["speculative_num_steps=5", "speculative_eagle_topk=8"]))
    assert (kw["speculative_num_steps"], kw["speculative_eagle_topk"], kw["speculative_num_draft_tokens"]) == (5, 8, 16)


def test_legacy_drafter_names():
    assert rd.canonical_drafter("eagle3") == "eagle3_chain4"
    assert rd.canonical_drafter("dspine") == "dspark"
    assert rd.canonical_drafter("dflash") == "dflash"
    assert set(rd.LEGACY_DRAFTERS.values()) <= set(rd.DRAFTERS)


def test_eagle3_tuned_needs_all_three_settings():
    with pytest.raises(ValueError, match="speculative_eagle_topk"):
        rd.engine_kwargs("eagle3_tuned", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8,
                         extra={"speculative_num_steps": 5, "speculative_num_draft_tokens": 16})
    kw = rd.engine_kwargs("eagle3_tuned", model="Qwen/Qwen3-8B", context_length=17000, mem_fraction=0.8,
                          extra={"speculative_num_steps": 5, "speculative_eagle_topk": 8,
                                 "speculative_num_draft_tokens": 32})
    assert kw["speculative_draft_model_path"] == rd.EAGLE3_DRAFT


def test_divergence_reports_first_differing_position(tmp_path):
    import json

    from analysis import fig_drafters

    def row(drafter, ids, **extra):
        return dict(drafter=drafter, context="8k", prompt_idx=0, out_hash=str(ids), output_ids=ids, **extra)

    for context in fig_drafters.CONTEXTS:
        rows = [row("none", [5, 6, 7]), row("dflash", [5, 6, 9]), row("eagle3_tree16", [5, 6, 7])]
        (tmp_path / f"drafters_{context}.jsonl").write_text(
            "\n".join(json.dumps(dict(r, context=context)) for r in rows))
    logged = [dict(row("none", [5, 6, 7]), context=c,
                   top_logprobs=[[[-0.1, 5], [-3.0, 1]], [[-0.2, 6], [-2.0, 2]], [[-0.7, 7], [-0.75, 9]]])
              for c in fig_drafters.CONTEXTS]
    (tmp_path / "logprobs.jsonl").write_text("\n".join(json.dumps(r) for r in logged))
    d = fig_drafters.divergence(str(tmp_path), [str(tmp_path / "logprobs.jsonl")])
    assert list(d.drafter) == ["dflash", "dflash"]
    assert list(d.position) == [2, 2]
    assert d.gap.iloc[0] == pytest.approx(0.05)
    assert d.took_second.all()
