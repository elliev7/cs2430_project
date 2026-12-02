"""CPU event replay for a supplied DFlash batch. See docs/dflash_sim.md."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .shapes import load_dims

TARGET = load_dims("qwen3-8b")
DRAFT = load_dims("qwen3-8b-dflash-b16")


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def finite(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


@dataclass(frozen=True)
class Step:
    request_id: str
    target_before: int
    query_tokens: int
    candidate_tokens: int
    committed_tokens: int
    target_slots_released: int
    target_after: int
    draft_after: int
    rejected_candidates: int | None
    target_peak_kv_bytes: int
    draft_peak_kv_bytes: int


def request_step(request_id, prompt_tokens, output_before, output_limit, block_size, produced,
                 *, ends_trace=False):
    """Replay a post-prefill round using upstream acceptance_lengths (new output tokens)."""
    integer(prompt_tokens, "prompt_tokens", 1)
    integer(output_before, "output_before", 1)
    integer(output_limit, "output_limit", 1)
    if type(block_size) is not int or block_size not in (1, DRAFT.block_size):
        raise ValueError("supported block sizes are 1 and 16")
    remaining = output_limit - output_before
    width = min(block_size, remaining + 1)
    integer(produced, "produced", 1)
    if produced > min(remaining, width):
        raise ValueError("committed tokens exceed verifier width or remaining output allowance")
    # One output token is known but not yet incorporated in target KV.
    before = prompt_tokens + output_before - 1
    draft_after = before if width > 1 else 0
    # At the generation cap or EOS a valid candidate can be truncated. Upstream
    # records produced tokens only, so final-round rejection is not identifiable.
    rejected = None if (ends_trace or produced == remaining) and width > 1 else width - produced
    return Step(request_id, before, width, width - 1, produced, width - produced,
                before + produced, draft_after, rejected, (before + width) * TARGET.kv_bytes_per_token,
                (before + width) * DRAFT.kv_bytes_per_token if width > 1 else 0)


@dataclass(frozen=True)
class BatchTiming:
    draft_ms: float
    elapsed_ms: float
    copy_wait_ms: float
    h2d_bytes: int
    layer_events: list[dict]


def time_batch(draft_ms, verify_layer_ms, copy_bytes, bandwidth_gbps, slots=2):
    """One copy stream, prefetch from draft start, round-robin reusable GPU buffers.

    Durations are for the supplied batch. copy_bytes contains unique bytes requested
    by the allocator per layer. A slot is reusable after its consuming layer ends.
    """
    finite(draft_ms, "draft_ms")
    finite(bandwidth_gbps, "bandwidth_gbps", positive=True)
    integer(slots, "slots", 1)
    if not verify_layer_ms or len(copy_bytes) != len(verify_layer_ms):
        raise ValueError("supply one copy byte count per verifier layer")
    copy_end = 0.0
    compute_end = draft_ms
    wait_ms = 0.0
    free_at = [0.0] * slots
    transfer_index = 0
    events = []
    for layer, (duration, size) in enumerate(zip(verify_layer_ms, copy_bytes)):
        finite(duration, "verify layer time", positive=True)
        integer(size, "copy bytes")
        copy_start = ready = None
        slot = None
        wait = 0.0
        if size:
            slot = transfer_index % slots
            transfer_index += 1
            copy_start = max(copy_end, free_at[slot])
            ready = copy_start + size / (bandwidth_gbps * 1e6)
            copy_end = ready
            wait = max(0.0, ready - compute_end)
        compute_start = compute_end + wait
        compute_end = compute_start + duration
        if slot is not None:
            free_at[slot] = compute_end
        events.append(dict(layer=layer, slot=slot, bytes=size, copy_start_ms=copy_start,
                           copy_end_ms=ready, verify_start_ms=compute_start,
                           verify_end_ms=compute_end, wait_ms=wait))
        wait_ms += wait
    return BatchTiming(draft_ms, compute_end, wait_ms, sum(copy_bytes), events)


def execute_batch(steps, timing, bandwidth_gbps, slots=2):
    """Execute one homogeneous decode batch using batch-level times and unique copy bytes."""
    if not steps:
        raise ValueError("an execution batch must have at least one request")
    if len({step.request_id for step in steps}) != len(steps):
        raise ValueError("a request can appear at most once in a batch")
    draft_ms = finite(timing["draft_ms"], "draft_ms")
    if any((step.query_tokens == 1) != (draft_ms == 0) for step in steps):
        raise ValueError("ordinary decode needs zero draft time; DFlash needs positive draft time")
    layers = timing["verify_layer_ms"]
    if len(layers) != TARGET.layers:
        raise ValueError(f"Qwen3-8B requires {TARGET.layers} verifier layer times")
    return time_batch(draft_ms, layers, timing["copy_bytes"], bandwidth_gbps, slots)


def replay(config):
    """Replay already-prefilled requests together until each supplied trace ends."""
    block = config["block_size"]
    if type(block) is not int or block not in (1, DRAFT.block_size):
        raise ValueError("supported block sizes are 1 and 16")
    finite(config["bandwidth_gbps"], "bandwidth_gbps", positive=True)
    integer(config.get("slots", 2), "slots", 1)
    requests = config["requests"]
    if not requests:
        raise ValueError("empty request list")
    outputs = {}
    for row in requests:
        key = row["id"]
        if not isinstance(key, str) or not key or key in outputs:
            raise ValueError("request IDs must be unique nonempty strings")
        integer(row["prompt_tokens"], "prompt_tokens", 1)
        integer(row["output_limit"], "output_limit", 1)
        lengths = row["acceptance_lengths"]
        if not isinstance(lengths, list):
            raise ValueError("acceptance_lengths must be a list")
        if "block_size" in row and row["block_size"] != block:
            raise ValueError("mixed block sizes in one trace")
        if "output_tokens" in row and 1 + sum(lengths) != row["output_tokens"]:
            raise ValueError("round progress does not sum to captured output length")
        # A trace may end at EOS before its configured generation limit.
        outputs[key] = 1
    rounds = []
    clock = 0.0
    count = max(len(row["acceptance_lengths"]) for row in requests)
    inputs = config["round_timings"]
    if len(inputs) != count:
        raise ValueError("provide an explicit batch timing and copy plan for each round")
    for index, timing in enumerate(inputs):
        steps = []
        for row in requests:
            if index < len(row["acceptance_lengths"]):
                key = row["id"]
                step = request_step(key, row["prompt_tokens"], outputs[key], row["output_limit"],
                                    block, row["acceptance_lengths"][index],
                                    ends_trace=index + 1 == len(row["acceptance_lengths"]))
                steps.append(step)
                outputs[key] += step.committed_tokens
        result = execute_batch(steps, timing, config["bandwidth_gbps"], config.get("slots", 2))
        rounds.append(dict(round=index, start_ms=clock, steps=[asdict(s) for s in steps],
                           timing=asdict(result)))
        clock += result.elapsed_ms
    return dict(source=config["source"], prefill_output_tokens=len(requests),
                output_tokens=outputs, decode_ms=clock, rounds=rounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    with args.trace.open() as f:
        config = json.load(f)
    result = replay(config)
    if args.summary:
        rounds = result.pop("rounds")
        result["verification_batches"] = len(rounds)
        result["copy_wait_ms"] = sum(r["timing"]["copy_wait_ms"] for r in rounds)
        result["h2d_bytes"] = sum(r["timing"]["h2d_bytes"] for r in rounds)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
