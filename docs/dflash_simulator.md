# DFlash execution replay

Run these commands from the repository root. The replay and GH200 calibration use Python's standard library and the Qwen model configurations in this repository.

    python3 -m simulator.dflash_sim simulator/examples/dflash_batch.json --summary
    python3 -m simulator.dflash_gh200 validate

The first command executes three decode batches with two initially active requests. The fixture uses synthetic progress, timings and transfer sizes. It produces 8 and 7 total output tokens, including one prefill token per request, and 2.95 ms of transfer wait. Omit `--summary` for per-request progress and a per-layer compute/copy timeline. Layer times are relative to the beginning of their batch. Each round also records its absolute decode start time.

## Execution interface for the scheduler and allocator

1. For each scheduled request call `request_step(id, prompt_tokens, output_before, output_limit, block_size, produced, ends_trace=...)`. The request has already completed prefill. The source of truth for `produced` is DFlash's per-round `acceptance_lengths` entry, which counts newly emitted output tokens. Prefill emits one token. A full block of 16 contains that known token and 15 candidates. Near the limit the verifier width is `min(block_size, output_limit - output_before + 1)`. A request that finishes during prefill has zero verifier rounds. [Pinned DFlash generation loop](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py)
2. Call `execute_batch(steps, timing, bandwidth_gbps, slots=2)` once for the supplied homogeneous batch. The timing dictionary contains one batch-wide `draft_ms`, 36 `verify_layer_ms` durations and 36 `copy_bytes` counts. The caller resolves KV residency and shared-prefix references before supplying unique host-to-device bytes. For ordinary decode use block size 1 and zero draft time. Batch sizes greater than one require explicit batch timing inputs. The engine schedules a single ordered H2D stream across reusable staging buffers, starting at the draft boundary; each layer waits for its data, and each slot can be reused after its consuming layer completes.
3. Advance the scheduler clock by `elapsed_ms`. Apply each step's committed-token count, target cache length after crop, draft cache length after crop and released target slots. At the final round, rejection and output-limit or EOS truncation can yield the same recorded progress. The raw rejection count is unknown in that case. KV byte fields are logical per-request peaks for the target or draft at its own phase. Physical allocation requires the allocator to account for overlap, residency, block rounding, shared prefixes and temporary staging separately.

The CLI executes already-admitted requests in synchronized rounds and removes finished requests. Admission, prefill latency, policy selection, migration, D2H write-back and end-to-end queue latency belong to the server integration. Overlap assumes one copy engine with explicit layer dependencies. Copy-induced compute slowdown can require different timing inputs. The upstream LLMServingSim guide documents an uncharged external drafter. This implementation uses an explicit block-draft duration and can be called independently from a Python scheduler. [LLMServingSim guide](https://llmservingsim.ai/docs/examples/advanced/speculative-decoding)

## Serving replay with a physical KV budget

    python3 -m simulator.dflash_server simulator/examples/dflash_server.json --kv-budget-mb 450 --summary
    python3 -m simulator.dflash_server simulator/examples/dflash_server.json --kv-budget-mb 650 --summary

The FCFS server admits arrivals at scheduling boundaries, charges the supplied serial prefill duration and continuously batches active decode requests. It reserves request-private target and draft KV through the output limit at admission. The target prefix is stored once per document and remains warm for the run. Private target suffixes and draft KV stay on the GPU. CPU-resident target prefixes are copied through reusable GPU staging slots once per distinct document per layer per batch. The cap includes those slots. These are KV payload reservations, before real allocator page rounding, on a device whose weights and non-KV workspace have already been accounted for. An infeasible single request yields an explicit error.

The fixture has three requests for two documents. At 450 decimal MB the scheduler records six memory-related deferral events, including repeated checks on the same waiting request. At 650 MB it records zero. Both runs produce 30 tokens. The two questions about document A share a staged copy when batched, reducing total H2D from 1,811,939,328 to 905,969,664 bytes. Omit the summary flag to inspect free and required bytes at each deferral. These results exercise accounting under assumed timings. Physical pressure on a real serving system and throughput under Pie's policy require independent validation.

## Archived GH200 calibration

The validation command reads the checked-in 8k and 16k SPEED-Bench sweeps and per-layer profiles. For each context and block size, prompts 0–2 calibrate the model. The preallocated all-resident arm sets the base wall time. Instrumented layer durations determine the relative verifier-layer weights. The non-layer share of speculative wall time includes the drafter, sampling, target head and dispatch; assigning that share to the draft interval is an approximation. Runs with 18 resident layers set a per-offloaded-layer time penalty after the modeled copy wait. The transfer bandwidth comes from the 64 MiB pinned H2D measurement (340.46 GB/s). The exporter covers the measured resident-layer counts 0, 9, 18, 27, 32 and 36, with two staging slots. [GH200 archive](../results/gh200)

Validation compares predicted **mean decode-step duration** with measured decode time divided by the recorded number of verification steps. It evaluates prompts 3–5 at all six resident-layer counts. In the validation stream the mean request length and unflushed suffix are approximated. Partial final blocks use the full-block timing profile. The results below are retrospective, within the same benchmark sessions.

| Mode | Held-out rows | Mean absolute percentage error | Largest configuration-average error |
|---|---:|---:|---:|
| Ordinary, block 1 | 36 | 1.90% | 11.81% at 16k, zero resident layers |
| DFlash, block 16 | 36 | 0.64% | 1.75% at 8k, zero resident layers |

These figures quantify fitted batch-one step duration. They leave standalone draft latency, per-round acceptance on Qasper, transfer stall attribution and multi-request serving throughput unvalidated. Close placements can change order within these errors.

## Replay one prompt using the fitted GH200 timings

Example single-line request file for `/tmp/kvplace-request.json`:

    {"id":"example","source":"synthetic progress","block_size":16,"prompt_tokens":8192,"output_limit":9,"acceptance_lengths":[3,4,1]}

    python3 -m simulator.dflash_gh200 trace /tmp/kvplace-request.json --context-k 8 --block-size 16 --resident-layers 18 > /tmp/kvplace-replay.json
    python3 -m simulator.dflash_sim /tmp/kvplace-replay.json --summary

Select the context bucket corresponding to your prompt length. Applying an 8k or 16k profile to a different length is an extrapolation. A captured JSONL file with multiple requests can be used with the exporter’s `--id REQUEST_ID` option.

## Collect acceptance on the optional GH200

On a CUDA machine with the project's pinned DFlash package, provide one JSON object per line with `id` and `prompt` (complete document followed by the question). The collector uses the pinned target, drafter and tokenizer revisions and greedy decoding. Use a warm-up prompt and exclude it from timing analysis.

    python -m simulator.dflash_capture prompts.jsonl --block-size 16 --output-limit 128 > rounds.jsonl

Each row includes DFlash's actual output length and per-round progress, verifier widths, forward durations for each model, first-token time and total decode time. CUDA events measure the stream interval around model forward calls. Work such as sampling and the external draft LM-head call is outside those intervals. Instrumentation can affect timing. The capture hooks and replay semantics were exercised locally against the pinned generation loop with tiny CPU models. A real GH200 capture is pending.

    .venv/bin/python -m pytest tests/test_dflash_sim.py -q
