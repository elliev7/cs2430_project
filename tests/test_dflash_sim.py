import json
import time
from pathlib import Path

import pytest

from simulator.dflash_sim import replay, request_step, time_batch

EXAMPLE = Path(__file__).resolve().parents[1] / "simulator/examples/dflash_batch.json"


def test_example_microbatch_and_prefill():
    result = replay(json.loads(EXAMPLE.read_text()))
    assert result["output_tokens"] == {"paper-a": 8, "paper-b": 7}
    assert [len(r["steps"]) for r in result["rounds"]] == [2, 2, 1]
    assert result["decode_ms"] == pytest.approx(24.05)


def test_rejection_and_final_clipping():
    first = request_step("a", 128, 1, 24, 16, 1)
    assert (first.query_tokens, first.candidate_tokens, first.target_slots_released) == (16, 15, 15)
    assert (first.target_after, first.draft_after) == (129, 128)
    assert first.target_peak_kv_bytes == 144 * 147456
    assert first.draft_peak_kv_bytes == 144 * 20480
    last = request_step("a", 128, 23, 24, 16, 1)
    assert last.query_tokens == 2 and last.target_slots_released == 1
    ordinary = request_step("a", 128, 1, 3, 1, 1)
    assert ordinary.draft_after == ordinary.draft_peak_kv_bytes == 0
    with pytest.raises(ValueError):
        request_step("a", 128, 23, 24, 16, 2)


def test_copy_engine_serialization_and_slot_lifetime():
    # 1 MB per ms, copies take 2ms; 4ms of draft overlap covers the first two.
    fast = time_batch(4, [3, 3, 3], [2000000]*3, 1, slots=2)
    slow = time_batch(4, [3, 3, 3], [2000000]*3, 1, slots=1)
    assert fast.elapsed_ms == 13 and fast.copy_wait_ms == 0
    assert fast.layer_events[2]["copy_start_ms"] == 7
    assert slow.elapsed_ms == 17 and slow.copy_wait_ms == 4
    with pytest.raises(ValueError):
        time_batch(1, [2], [100], 0)


@pytest.mark.parametrize("block", [1, 16])
def test_reference_dflash_cpu(block, monkeypatch):
    # Tiny random weights. This tests the pinned real generation loop without downloads.
    torch = pytest.importorskip("torch")
    dm = pytest.importorskip("dflash.model")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from simulator.dflash_capture import capture

    def config(layers):
        cfg = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48,
                          num_hidden_layers=layers, num_attention_heads=2,
                          num_key_value_heads=1, head_dim=16, max_position_embeddings=128)
        cfg._attn_implementation = "sdpa"
        return cfg

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        target = Qwen3ForCausalLM(config(3)).eval()
        cfg = config(1)
        cfg.num_target_layers, cfg.block_size, cfg.mask_token_id = 3, 16, 31
        draft = dm.DFlashDraftModel(cfg).eval()
        monkeypatch.setattr(dm, "_cuda_time", time.perf_counter)
        ids = torch.tensor([[1, 2, 3, 4]])
        row = capture("tiny", target, draft, ids, block, 19, None)
    before = 1
    widths = []
    for produced in row["acceptance_lengths"]:
        step = request_step("tiny", 4, before, 19, block, produced)
        widths.append(step.query_tokens)
        before += step.committed_tokens
    assert before == row["output_tokens"] == 19
    assert widths == row["verify_widths"]
    assert len(row["draft_forward_ms"]) == (len(widths) if block == 16 else 0)


def test_gh200_capture_to_replay(tmp_path):
    from argparse import Namespace
    from simulator.dflash_gh200 import make_trace

    first = dict(id="one", prompt_tokens=8192, output_limit=20, output_tokens=7,
                 block_size=16, acceptance_lengths=[2, 4], source="synthetic EOS fixture")
    second = dict(first, id="two", acceptance_lengths=[], output_tokens=1)
    path = tmp_path / "requests.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    args = Namespace(request=path, id="one", context_k=8, block_size=16,
                     tail_tokens=64, resident_layers=18)
    result = replay(make_trace(args))
    assert result["output_tokens"] == {"one": 7}
    assert result["rounds"][0]["timing"]["h2d_bytes"] == (8192 - 64) * 4096 * 18
    assert result["rounds"][1]["steps"][0]["rejected_candidates"] is None
    args.id = "two"
    assert replay(make_trace(args))["rounds"] == []
    args.id = None
    with pytest.raises(ValueError, match="exactly one request"):
        make_trace(args)


def test_archive_holdout():
    from simulator.dflash_gh200 import validate

    rows = validate()
    assert {(r["context_k"], r["block_size"]) for r in rows} == {(8, 1), (8, 16), (16, 1), (16, 16)}
    assert sum(r["held_out_cases"] for r in rows) == 72
    assert all(r["simulated_ms"] > 0 and r["observed_ms"] > 0 for r in rows)


def test_fcfs_pressure_and_shared_transfer():
    from simulator.dflash_server import serve

    cfg = json.loads(EXAMPLE.with_name("dflash_server.json").read_text())
    tight = serve(cfg, 450_000_000)
    loose = serve(cfg, 650_000_000)
    assert tight["output_tokens"] == loose["output_tokens"] == {"a1": 10, "a2": 10, "b1": 10}
    assert tight["memory_deferral_events"] > 0 and loose["memory_deferral_events"] == 0
    assert tight["peak_kv_bytes"] <= tight["budget_bytes"]
    assert tight["h2d_bytes"] == 2 * loose["h2d_bytes"]
    for evt in tight["events"]:
        if evt["event"] == "kv_deferral":
            assert evt["free_bytes"] < evt["required_bytes"]
    with pytest.raises(ValueError, match="cannot fit"):
        serve(cfg, 320_000_000)


def test_fcfs_prefill_only_and_idle_gap():
    from simulator.dflash_server import serve

    cfg = json.loads(EXAMPLE.with_name("dflash_server.json").read_text())
    cfg["requests"] = [dict(cfg["requests"][0], id=str(i), acceptance_lengths=[], arrival_ms=t)
                       for i, t in enumerate((2, 50))]
    out = serve(cfg, 450_000_000)
    assert out["output_tokens"] == {"0": 1, "1": 1}
    assert out["completion_ms"] == {"0": 4, "1": 52}
    assert out["elapsed_ms"] == 50 and out["h2d_bytes"] == 0
