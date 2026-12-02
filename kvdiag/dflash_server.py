"""Small FCFS serving replay with static, warm verifier prefixes and a physical KV cap."""
import argparse
from collections import deque
import json
from pathlib import Path

from .dflash_sim import DRAFT, TARGET, execute_batch, finite, integer, request_step


def serve(config, budget_bytes):
    """Run one FCFS instance. Reserve private KV to the output limit at admission."""
    integer(budget_bytes, "budget_bytes", 1)
    block = config["block_size"]
    if type(block) is not int or block not in (1, DRAFT.block_size):
        raise ValueError("supported block sizes are 1 and 16")
    max_batch = integer(config["max_batch"], "max_batch", 1)
    slots = integer(config.get("slots", 2), "slots", 1)
    bandwidth = finite(config["bandwidth_gbps"], "bandwidth_gbps", positive=True)
    prefixes = config["prefixes"]
    layer_bytes = TARGET.kv_bytes_per_token // TARGET.layers
    resident_bytes = 0
    host_lengths = []
    for prefix in prefixes.values():
        n = integer(prefix["tokens"], "prefix tokens", 1)
        if prefix["tier"] == "gpu":
            resident_bytes += n * TARGET.kv_bytes_per_token
        elif prefix["tier"] == "host":
            host_lengths.append(n)
        else:
            raise ValueError("prefix tier must be gpu or host")
    # One slot holds one layer's distinct host prefixes for a whole batch.
    staging = slots * layer_bytes * sum(sorted(host_lengths, reverse=True)[:max_batch])
    fixed_bytes = resident_bytes + staging
    if fixed_bytes > budget_bytes:
        raise ValueError("warm GPU prefixes and staging exceed the KV budget")

    requests = {}
    reservations = {}
    for row in config["requests"]:
        key = row["id"]
        if not isinstance(key, str) or not key or key in requests:
            raise ValueError("request IDs must be unique nonempty strings")
        n = integer(row["prompt_tokens"], "prompt_tokens", 1)
        limit = integer(row["output_limit"], "output_limit", 1)
        finite(row["arrival_ms"], "arrival_ms")
        finite(row["prefill_ms"], "prefill_ms")
        prefix_tokens = prefixes[row["prefix"]]["tokens"]
        if n < prefix_tokens:
            raise ValueError("prompt is shorter than its declared shared prefix")
        # The reference crops the final block to remaining capacity. Full private
        # reservation bounds provisional slots as well as committed suffix KV.
        reservations[key] = (n - prefix_tokens + limit) * TARGET.kv_bytes_per_token
        if block > 1:
            reservations[key] += (n + limit) * DRAFT.kv_bytes_per_token
        if fixed_bytes + reservations[key] > budget_bytes:
            raise ValueError(f"request {key} cannot fit even when running alone")
        if "output_tokens" in row and 1 + sum(row["acceptance_lengths"]) != row["output_tokens"]:
            raise ValueError(f"captured output length mismatch for {key}")
        requests[key] = row
    if not requests:
        raise ValueError("empty request list")

    pending = deque(sorted(requests, key=lambda k: requests[k]["arrival_ms"]))
    active = []
    progress = {k: 0 for k in requests}
    next_round = {k: 0 for k in requests}
    traces = []
    finished = {}
    clock = requests[pending[0]]["arrival_ms"]
    peak = used = fixed_bytes
    h2d_bytes = 0
    wait_ms = 0.0
    while pending or active:
        if not active:
            clock = max(clock, requests[pending[0]]["arrival_ms"])
        while pending and len(active) < max_batch:
            key = pending[0]
            row = requests[key]
            if row["arrival_ms"] > clock:
                break
            need = reservations[key]
            if used + need > budget_bytes:
                traces.append(dict(event="kv_deferral", id=key, time_ms=clock,
                                   free_bytes=budget_bytes-used, required_bytes=need))
                break
            pending.popleft()
            used += need
            peak = max(peak, used)
            traces.append(dict(event="admit", id=key, time_ms=clock,
                               queue_ms=clock-row["arrival_ms"], allocated_kv_bytes=used))
            clock += row["prefill_ms"]
            progress[key] = 1
            if row["acceptance_lengths"]:
                active.append(key)
            else:
                finished[key] = clock
                used -= need

        if not active:
            continue
        steps = []
        for key in active:
            row = requests[key]
            i = next_round[key]
            produced = row["acceptance_lengths"][i]
            steps.append(request_step(key, row["prompt_tokens"], progress[key], row["output_limit"],
                                      block, produced, ends_trace=i+1 == len(row["acceptance_lengths"])))
        host = {requests[k]["prefix"] for k in active
                if prefixes[requests[k]["prefix"]]["tier"] == "host"}
        unique_bytes = sum(prefixes[k]["tokens"] * layer_bytes for k in host)
        profile = config["batch_profiles"][str(len(active))]
        timing = dict(draft_ms=profile["draft_ms"], verify_layer_ms=profile["verify_layer_ms"],
                      copy_bytes=[unique_bytes] * TARGET.layers)
        result = execute_batch(steps, timing, bandwidth, slots)
        traces.append(dict(event="decode", time_ms=clock, request_ids=list(active),
                           elapsed_ms=result.elapsed_ms, h2d_bytes=result.h2d_bytes,
                           copy_wait_ms=result.copy_wait_ms,
                           committed={s.request_id: s.committed_tokens for s in steps}))
        clock += result.elapsed_ms
        h2d_bytes += result.h2d_bytes
        wait_ms += result.copy_wait_ms
        for step in steps:
            key = step.request_id
            progress[key] += step.committed_tokens
            next_round[key] += 1
            if next_round[key] == len(requests[key]["acceptance_lengths"]):
                used -= reservations[key]
                finished[key] = clock
        active = [k for k in active if k not in finished]

    elapsed = clock - min(r["arrival_ms"] for r in requests.values())
    return dict(source=config["source"], budget_bytes=budget_bytes, peak_kv_bytes=peak,
                fixed_prefix_bytes=resident_bytes, staging_bytes=staging, h2d_bytes=h2d_bytes,
                copy_wait_ms=wait_ms, memory_deferral_events=sum(t["event"] == "kv_deferral" for t in traces),
                output_tokens=progress, completion_ms=finished, elapsed_ms=elapsed,
                output_tokens_per_s=1000 * sum(progress.values()) / elapsed if elapsed else None,
                events=traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--kv-budget-mb", type=int, required=True, help="decimal MB")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    result = serve(json.loads(args.workload.read_text()), args.kv_budget_mb * 10**6)
    if args.summary:
        del result["events"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
