# LLMServingSim evaluation for DFlash KV placement

November 28, 2026. Follows [the handoff](dflash_handoff.md). Result: upstream's scheduler and KV
allocator support the serving experiment's mechanics, and all four decision criteria were
demonstrated on a running upstream build. Two gaps remain before its numbers mean anything for
us: it has no Qwen3-8B or GH200 timing data, and it has no hook for choosing which prefix to evict.

## What was run

| | |
|---|---|
| Upstream | `casys-kaist/LLMServingSim` at `4c7f0ad9` (2026-11-20), cloned to `~/code/LLMServingSim` |
| Submodules | `astra-sim` at `434a2a4` with chakra, fmt, spdlog, analytical network and memory backends. `ns-3` and `csg-htsim` were not fetched (the clone stalled; `compile.sh` does not build them) |
| Image | `astrasim/tutorial-micro2024@sha256:567a0f02…9305`, linux/amd64, run under emulation on OrbStack (arm64). Docker Desktop's daemon was not running; OrbStack was started with `orb start` |
| Build | `./scripts/compile.sh` succeeded; log in `logs/llmservingsim/compile.log` |
| Stock example | First entry of `serving/run.sh`, unchanged: 10 requests, 591 generated tokens, mean TPOT 11.18 ms. Command and output in `logs/llmservingsim/stock_example.log` |

`scripts/docker-sim.sh` starts an interactive shell, so the container was started detached with
the same image, mount and `pip3 install` line (`docker run -d … sleep infinity`). It is still
running as `servingsim_docker`.

No upstream file was edited. [`examples/llmservingsim/probe.py`](../examples/llmservingsim/probe.py)
wraps upstream functions at run time and logs events;
[`make_inputs.py`](../examples/llmservingsim/make_inputs.py) writes the traces and cluster configs
into the upstream checkout (`workloads/kvplace/`, `configs/cluster/kvplace_*blocks.json`).

```sh
python3 examples/llmservingsim/make_inputs.py ~/code/LLMServingSim
cd ~/code/LLMServingSim
docker --context orbstack exec -i -e KVPROBE_OUT=outputs/kvplace/two_shared_138.jsonl \
  servingsim_docker timeout 120 python - \
  --cluster-config configs/cluster/kvplace_138blocks.json --block-size 16 \
  --dataset workloads/kvplace/two_shared.jsonl --output outputs/kvplace/two_shared_138.csv \
  --num-reqs 2 < ~/code/kvplace/examples/llmservingsim/probe.py
```

Probe event logs and per-request CSVs are archived in `results/llmservingsim/`.

**Stand-in model.** Every run below uses upstream's bundled `meta-llama/Llama-3.1-8B` on
`RTXPRO6000`. Block and token counts are real allocator behaviour. Every time is a Llama/RTX
number and says nothing about Qwen3-8B on a GH200.

## Scheduler and allocator (handoff step 2)

Trace `two_shared`: a1 and a2 share a 2048-token document (128 full 16-token blocks), each adds a
32-token question and generates 64 tokens. a2 arrives at 300 ms while a1 is decoding. One block
is 2 MiB for the stand-in model.

| Cap (blocks) | Shared blocks | First allocation that failed | Action | Deferrals | Finish a1 / a2 (ms) |
|---|---|---|---|---|---|
| 512 | IDs 0–127, ref count 2 | none | — | 0 | 836 / 1066 |
| 138 | IDs 0–127, ref count 2 | 707.0 ms, a2 growing by 1 token: required 1, free 0 | a2 preempted (held 132) | 10 | 833 / 1189 |
| 135 | IDs 0–127, ref count 2 | 472.7 ms, a1 growing by 1 token: required 1, free 0 | a2 preempted (held 131) | 30 | 829 / 1416 |

- **Sharing.** a2's admission allocates 2 new blocks (IDs 132–133) and takes references on a1's
  128 prefix blocks. This is the vLLM block pool: chained block hashes, reference counts.
- **Admission.** Upstream reserves the request's current sequence length, not its output limit,
  and grows one block at a time during decode. At cap 138 a2 is admitted with 6 blocks free. Our
  `dflash_server` reserves to the output limit, so by its rule a1 would hold 134 blocks and a2's
  6 private blocks would not fit in the remaining 4 (not run on this trace).
- **Capacity pressure.** A running request that cannot grow preempts the most recently admitted
  running request. The preempted request releases its blocks, keeps their hashes, and waits at the
  head of the queue. A waiting request never preempts; it is deferred (`admission_deferred`
  events, e.g. 718.5 ms at cap 138: required 5, free 4). Deferral counts include repeated checks.
- **Batch membership** is logged per batch (`batch` events). At cap 512: 21 batches of a1 alone,
  44 joint, 20 of a2 alone.

## DFlash integration (handoff step 3)

Upstream's speculative decoding follows vLLM: a caught-up request schedules 1 known token plus N
drafts, commits 1 + accepted, and rolls back the rest. With `--num-speculative-tokens 15` that is
DFlash's width-16 verifier call. The first output token comes from prefill in both.

Four things DFlash needs are not upstream features. The probe supplies each with a wrapper:

| Need | Upstream today | Wrapper | Upstream change it implies |
|---|---|---|---|
| Per-request committed lengths | `AcceptanceModel.draw(n_draft)` has no request identity; rates are global | `draw` reads the request from the completing batch | pass `req` to `draw` (2 lines) |
| Shortened final round | always drafts N, discards overshoot at commit | `_draft_tokens_for` clamps to remaining output | 1 line |
| Draft time | separate-model drafter is free, with a warning | one `dflash_draft` row per verifier batch in `generate_trace` | a per-batch latency row |
| Drafter KV | only MTP modules add KV | `MemoryModel._drafter_kv_parts` adds 20,480 B/token | 1 list entry |

Check, trace `dflash_two` (a1: 24 output tokens, rounds commit 5, 1, 16, 1; a2: 10 tokens, rounds
commit 3, 3, 3), compared with `kvdiag.dflash_sim.request_step` by
[`compare_dflash.py`](../examples/llmservingsim/compare_dflash.py):

- All 7 rounds match on target KV before the call, verifier width, candidates, committed and
  rejected tokens. This covers a partial rejection (11 of 15), a full rejection, a full
  acceptance, and shortened final rounds (width 2 and width 4).
- Draft time is charged once per verifier batch: 4 batches, 38 ms (assumed 8 ms alone, 10 ms for
  two), and total simulated time rises from 0.151 s to 0.189 s.
- Drafter KV grows a block from 2,097,152 to 2,424,832 bytes; the same memory holds 443 blocks
  instead of 512.

**Timing sources.** Hardware-derived: none for our setup. Assumed: draft time per batch. Stand-in:
all target-model times (Llama-3.1-8B, RTXPRO6000). Upstream also warns that attention was
profiled at one query per sequence only, so a width-16 verifier call is timed as width 1.

## Where a host-to-GPU prefix copy delays a batch

Trace `evict_recall`: a1 on document A, then b1 on document B, then a3 on A again.

| Cap | Host tier | a3 at admission | a3 TTFT |
|---|---|---|---|
| 512 | off or on | 128 blocks resident | 13.27 ms |
| 138 | off | 4 blocks resident, 2016 tokens recomputed | 86.88 ms |
| 138 | `--prefix-storage CPU` | 4 resident, 1984 tokens counted as host hits, `kv_load` 268,435,456 B | 14.32 ms |

- The two numbers in the last row do not describe the same quantity. The host-hit counter says
  1,984 tokens; the bytes charged are 2,048 tokens' worth (eight 256-token chunks at 131,072 B per
  token), because the host tier recalls whole chunks. Quote the bytes, not the token count.
- b1's allocation evicted A's prefix as a side effect of popping the free list
  (`BlockPool.get_new_blocks`). There is no eviction policy to configure.
- The recall is charged in `generate_trace` (`serving/core/trace_generator.py:2723`) as one
  `kv_load` row ahead of the batch's forward pass. It costs 1.05 ms for 256 MiB, which is the
  configured `cpu_mem.mem_bw` of 256 GB/s, fully exposed.
- It happens only when a request is admitted or resumed, in 256-token chunks. A running request's
  KV is always on the GPU.

This differs from our GH200 model in two ways. Ours fetches per layer on a copy stream that
overlaps the draft and earlier layers, and predicted zero exposed wait on all 36 calibration rows;
upstream charges the whole copy serially. Ours can hold a running request's prefix on the host;
upstream cannot.

## Decision

By the handoff's test, use upstream for the serving experiment: the traces show shared allocation,
capacity deferral and preemption, a charged DFlash round, and the point where a prefix copy delays
a batch.

What it still needs before it can produce results:

1. **Placement hook.** The experiment's variable is which document's prefix stays on the GPU.
   Upstream evicts in free-list order and preempts the newest running request. A policy needs an
   override of `BlockPool.get_new_blocks` (victim choice among unreferenced cached blocks) and
   possibly of the preemption victim in `Scheduler._schedule_running`. Per-round committed tokens
   are available in `Scheduler.add_done`.
2. **Timing.** There is no Qwen3-8B catalog entry, no GH200 hardware profile, and no width-16
   attention profile. Upstream's profiler needs vLLM on the GPU. Without it, upstream gives
   scheduling and memory behaviour with placeholder times.
3. **Copy model.** Serial, admission-only recall at a configured bandwidth. If the claim depends
   on overlap or on per-step fetches, that timing has to come from `kvdiag.dflash_sim.time_batch`.

Reusable regardless: the block pool and tiered manager (`serving/core/block_pool.py`,
`kv_cache_manager.py`), the vLLM-style scheduler, and the request trace format with token IDs.

## Review of this decision (November 28)

An adversarial review (`autoresearch/reason-261128/summary.md`, three blind judges, two rounds)
ranked "use upstream for the serving experiment" last and settled on a split by question:

- **Upstream, through `examples/llmservingsim/policy_bench.py`,** answers which eviction policy
  keeps more prefix on the GPU: hit and recompute fractions per policy and cap, and preemption
  counts, on held-out seeds. No upstream time or byte count is quoted as a GH200 result.
- **`kvdiag`** answers what a step and a recall cost at batch one on the GH200.
- **Neither** gives multi-request milliseconds, and the paper should not claim them.

The review's reasons: the four handoff criteria were each shown in a separate run and never in
one; upstream's stand-in step is 11.5 ms against 42 to 48 ms measured; its KV is 131,072 B per
token against our 147,456; and the committed-length agreement with the local replay is by
construction, since both are fed the same lengths. The review stopped at its two-round limit with
the winner still changing between rounds, so it is a bounded result and not a converged one.

## Hazards found

- A trace row that is first in a batch with a zero-byte `LOCAL` input makes the run spin at 100%
  CPU with growing memory and no error. Run under `timeout`.
- The stock example rewrites upstream's tracked `outputs/example_single_run.csv`, so the upstream
  checkout shows one modified file.
- The full `--recurse-submodules` clone stalled on this network for over 20 minutes. Fetch the
  five submodules above explicitly.
