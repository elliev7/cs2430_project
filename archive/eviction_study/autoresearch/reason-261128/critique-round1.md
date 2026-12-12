# Critique, round 1 (Critic)

Target: `candidate-A-round1.md` ("use upstream LLMServingSim for the serving experiment").

Verdict: the numbers in the write-up are almost all reproducible from the raw logs. The decision
drawn from them does not follow. The four criteria were each met in a different run, on a
stand-in model, partly by code the evaluator wrote; none of the runs contains the experiment's
independent variable.

## Part 1. Evidence audit

Method: parsed every `results/llmservingsim/*.jsonl` and `*.csv`, read the run logs, re-ran
`compare_dflash.py`, and read upstream `scheduler.py`, `kv_cache_manager.py`, `block_pool.py`,
`trace_generator.py` at `4c7f0ad` (checkout confirmed at that commit; only
`outputs/example_single_run.csv` modified, as the write-up says). No containers touched; no
upstream run was repeated, so "reproduced" means "the archived raw output says what the
write-up says", not "a fresh simulation gave the same output".

| # | Claim | Result | Evidence |
|---|---|---|---|
| 1 | Stock example: 10 requests, 591 tokens, mean TPOT 11.18 ms | Reproduced | `logs/llmservingsim/stock_example.log` |
| 2 | Shared blocks IDs 0-127, ref count 2, at caps 512/138/135 | Reproduced | `allocate` event for req 1 at 318,918,455 ns in all three logs: `shared_hit_blocks [0,127,128]`, `shared_hit_refcnt [2]`, `new_blocks [132,133,2]` |
| 3 | Cap 138: first failure 707.0 ms, a2 growing by 1, required 1 / free 0, a2 preempted holding 132 | Reproduced | `t_ns 707009763`, req 1, `ok false`; `preempt` req 1 `held_blocks 132` |
| 4 | Cap 135: first failure 472.7 ms, a1 growing by 1, required 1 / free 0, a2 preempted holding 131 | Reproduced | `t_ns 472686707`, req 0; `preempt` req 1 `held_blocks 131` |
| 5 | Deferral counts 0 / 10 / 30; preemptions 0 / 1 / 1 | Reproduced, with a caveat (below) | event counters |
| 6 | Finish times 836/1066, 833/1189, 829/1416 ms | Reproduced | CSV `end_time` 835.9/1065.6, 833.3/1189.3, 828.6/1415.8 |
| 7 | Cap 512 batches: 21 a1-only, 44 joint, 20 a2-only | Reproduced | `batch` events |
| 8 | Deferral example 718.5 ms: required 5, free 4 | Reproduced | `t_ns 718492932` |
| 9 | DFlash: all 7 rounds match the local replay | Reproduced (re-run, exit 0, output identical to `compare_dflash.txt`), but the test is weaker than stated (below) | re-run from repo root |
| 10 | Draft charged once per verifier batch: 4 batches, 38 ms, 0.151 s to 0.189 s | Reproduced | 4 `draft_charged` events (8+10+10+10); CSV end 150,620,317 vs 188,620,317 ns |
| 11 | Drafter KV: block 2,097,152 to 2,424,832 B; 443 blocks instead of 512 | Reproduced | `pool_blocks 443`; log "7088 tokens / 443 blocks" |
| 12 | a3 TTFT 13.27 / 86.88 / 14.32 ms | Reproduced | CSV TTFT 13,272,198 / 86,879,932 / 14,320,774 ns |
| 13 | `kv_load` 268,435,456 B costs 1.05 ms at 256 GB/s | Reproduced | 14,320,774 - 13,272,198 = 1,048,576 ns; `kv_load_bytes 268435456` on batch 130 |
| 14 | "1984 tokens recalled, kv_load 268,435,456 B" | Discrepancy (minor) | 1984 tokens is 124 blocks = 260,046,848 B. The charge is 128 blocks: `_charge_recall` bills `hits x bytes_per_block` of the 256-token host tier, re-fetching the 64 tokens (4 blocks) that are already resident. The row pairs two numbers that do not describe the same bytes |
| 15 | 4 blocks resident / 2016 tokens recomputed without host tier | Reproduced | `shared_hit_blocks [0,3,4]`, `new_tokens 2016` (includes the 32-token question, so not comparable with the 1984 in the next row) |
| 16 | Upstream's own speculative counters | Reproduced independently of the probe | log: 7 verification steps, 64 drafted, 25 accepted, 34 generated |
| 17 | No Qwen3-8B catalog entry, no GH200 profile, width-16 timed as width 1 | Reproduced | `configs/model/Qwen/` has 3-30B-A3B, 3-32B, 3.8-27B only; `profiler/perf/` has RTX4090 and RTXPRO6000 only; log warning `decode_q_len=16 was not profiled ... using 1` |
| 18 | Commands for the DFlash and evict/recall runs | Could not check | only the stock log records its command line. `--num-speculative-tokens 15`, `KVPROBE_DFLASH=` and `--prefix-storage CPU` appear in prose only; the write-up gives one command (two_shared_138). These runs are not reproducible from the archive as written |
| 19 | "a2 would not fit under `dflash_server`'s rule at cap 138" | Could not check | the write-up itself says "not run on this trace" |

### Caveats on reproduced claims

**Deferrals (claim 5).** The 10 and 30 are one episode each, polled repeatedly. All 10 events at
cap 138 are `(req 1, required 5, free 4)`; the 30 at cap 135 are 15 x `(1,3,2)` and 15 x `(1,3,1)`.
Every deferral in the archive is the re-admission of a request that had just been preempted. No
freshly arriving request was ever deferred: at cap 135, a2 arrives with 3 blocks free, needs 2, and
is admitted. The handoff's "capacity-related deferral" was therefore shown only on the
preempt-then-resume path.

**The four criteria were never met in one run.**

- Capacity runs (`two_shared_*`): `draft_tokens` is 0 in every batch. No speculation.
- DFlash runs: pool 443 blocks, minimum free 308, zero failed allocations. No pressure, no copy.
- Copy run (`evict_recall_138_CPU`): maximum batch membership is 1, no draft tokens, and the
  requests do not overlap in time (a1 ends at 824 ms, b1 arrives at 1500 ms, a3 at 3000 ms).
  The `kv_load` row delays a single-request prefill batch. No verifier batch exists in the run,
  so the fourth criterion ("where a host-to-GPU prefix copy makes a verifier batch wait") was
  located in source, not demonstrated in a trace.

Whether the draft-row insertion in `probe.py` (which positions itself by counting leading
`kv_load`/`kv_evict` rows) works in a batch that also carries a `kv_load` row is untested, and
that is the exact region of the documented 100%-CPU spin hazard.

### `probe.py`

- Non-DFlash wrappers (lines 50-136) are observers. `required_blocks` in `allocate` is the probe's
  own recomputation of `num_tokens_need_slot`; I compared it with upstream
  `kv_cache_manager.py:276-279` and it matches. `shared_hit_refcnt` is read after the allocation,
  which is the right moment. `t_ns` is the `schedule()` call time.
- DFlash wrappers (lines 139-204) change behaviour by design, so three of the four "DFlash"
  properties belong to the probe, not to upstream:
  - Draft time exists only as a fabricated `dflash_draft` row that copies field 10 from the
    neighbouring row. Upstream's own log still prints "the simulator has no second model to charge".
  - The shortened final round exists only because `draft_tokens_for` clamps with
    `req.output - req.num_tokens_reached`, which is the local replay's formula
    (`min(block, limit - out + 1) - 1`) written a second time.
  - `draw` falls back silently (`committed = 1` when the list runs out; `min(committed-1, n_draft)`)
    and assigns identities from a queue rebuilt with a filter that omits upstream's
    `num_computed_tokens >= num_tokens_reached` condition (`scheduler.py` add_done). It held on
    this trace; nothing checks it.
- Drafter KV is added to every block (line 176), so it is hashed, shared and evicted with the
  target prefix. `kvdiag/dflash_server.py:54` reserves drafter KV per request over the whole
  prompt, unshared. For two requests on one 2080-token prompt that is about 43 MB against 86 MB,
  roughly 18 blocks, in an experiment whose caps differ by 3 blocks. The two simulators disagree
  on memory and the comparison does not look at memory.

### `compare_dflash.py`

It can fail, but less of it is a test than the write-up implies.

- Circular: `committed` and `rejected`. The upstream side is `up["accepted"] + 1` and
  `up["rejected"]`, both emitted by the probe's `draw` from the same `acceptance_lengths` JSON
  that drives the local side. They can only differ if the draft count differs.
- By construction: verifier width and candidate count on shortened rounds (the clamp above).
- Real: `kv_before`. It comes from upstream's scheduler and would diverge if upstream's
  commit/rollback did not apply `1 + accepted`. But round k tests rounds 0..k-1, so the last
  round's commit is never checked, and upstream's actual committed count (`batch_done.committed`)
  is never read.
- "request 0: 24 output tokens (limit 24)" is computed from the config, not from upstream.
- `verify_batches != len(drafts)` compares two probe events. The +38 ms latency delta is printed,
  not asserted.

The independent confirmation is upstream's own summary (claim 16), which the write-up does not
cite. So "7 of 7 rounds match" is true and establishes that token-length bookkeeping agrees on one
7-round trace at no memory pressure. It establishes nothing about timing or memory.

## Part 2. Weaknesses of the decision

### W1. The handoff's test is a capability checklist, and the candidate treats passing it as sufficient (verified)

The test asks whether upstream can exhibit four mechanics. It does not ask whether upstream can
express the independent variable, or whether its numbers mean anything for the system under
study. The candidate's own three "still needs" items are exactly those missing things: the
placement hook (the variable), the timing (the dependent measure), and the copy model (the
mechanism). A decision that says "use X" followed by "X lacks the variable, the units and the
mechanism" is a decision to build, not to use. And per the audit, the checklist itself passed
only piecewise, with criterion 4 never shown on a verifier batch.

### W2. Upstream's memory model makes placement nearly free, so the experiment has no signal (verified)

`kv_cache_manager.py` module docstring and `_write_down`: the host tier is an inclusive
write-through whose latency is not charged; `block_pool.py:get_new_blocks`: eviction "costs
nothing ... in any mode". With the host tier on, every prefix is always on the host for free
(`evict_recall_138_CPU.log`: CPU memory 256 MB at 1.0 s, before any eviction) and losing GPU
residency costs one admission-time recall: 1.05 ms against a 13.27 ms TTFT and an 11.48 ms step.
A retain-A versus retain-B comparison in this model can differ by about 1 ms per re-admission.
With the host tier off the cost is a recompute (86.88 ms), which is a prefix-cache eviction
study and has nothing to do with NVLink-C2C. Neither setting represents "what a host-to-GPU
fetch costs a verifier batch".

### W3. Upstream cannot represent the GH200 finding at all (verified)

- The GH200 archive varies resident target layers (0, 9, 18, 27, 32, 36;
  `docs/dflash_sim.md:29`). Upstream's unit is a 16-token block spanning all layers. Per-layer
  residency is not expressible, so none of the 72 held-out calibration rows can be replayed
  upstream.
- A running request's KV is always on the GPU upstream (write-up line 114-115). The project's
  model streams a host-resident prefix every layer of every batch, overlapped with the draft
  (`dflash_sim.md:13`, `dflash_server.py:108-114`). That is the mechanism behind "zero exposed
  wait on all 36 rows" and the flat DFlash curve (30.51 / 30.23 / 29.60 tok/s at 36 / 18 / 0
  resident layers, `final_presentation_plan.md`). Upstream charges copies serially and only at
  admission, so it would predict the opposite sign of the project's headline result if pushed
  to per-step fetches, and predicts nothing if not.
- The effect to resolve is about 3% in DFlash throughput. The local replay's held-out error is
  0.64% mean, 1.75% worst configuration. Upstream's error for this system is unknown and
  unknowable by Nov 30.

### W4. Stand-in results support no claim about Qwen3-8B on a GH200 (verified)

Write-up line 40-41 says so itself. Concretely: stand-in decode step 11.48 ms against a measured
GH200 Qwen3-8B 8k ordinary step of 42-48 ms (`python3 -m kvdiag.dflash_gh200 validate`); block
size 131,072 B/token against Qwen3-8B's 147,456; width-16 attention timed as width 1 (log
warning); draft time an assumed 8/10 ms. Getting real numbers needs upstream's profiler, which
needs vLLM 0.31 / CUDA 13 on the target GPU, on aarch64, for a model with no catalog entry. The
team has "at most one optional GH200 session" and has reserved it for Qasper acceptance capture.
Every figure produced upstream by Nov 30 would be in Llama/RTX units with an invented draft cost.

### W5. The local replay already runs the priority experiment; upstream needs a fork (verified for the local side, argument for effort)

`kvdiag/dflash_server.py` takes `prefixes: {A: {tier: host}, B: {tier: gpu}}`. The two forced
placements, which the plan names as the first thing to keep if integration slips, are a config
edit away, in Qwen3-8B bytes at the measured 340.46 GB/s; both fixture commands run today and 37
tests pass. Its gaps (static tiers, no preemption, reserve-to-output-limit admission, FCFS only)
are about 150 lines of the team's own Python. The upstream path needs: an eviction-victim
override, possibly a preemption-victim override, four DFlash monkeypatches kept alive, a Qwen3-8B
model config, a new per-step copy model or a bridge to `time_batch`, all inside an amd64
container under emulation on one Mac, with a known silent-spin hazard, a submodule clone that
stalled for 20 minutes, and two teammates who have not set it up. Effort estimate is my
argument; the list of missing pieces is the candidate's own.

### W6. Schedule (verified against the plan)

Simulator selection was a Day 1 (Nov 27) item. It is Day 2. The Day 2 evening handoff is an
integrated four-request replay; Day 3 freezes "the simulator revision, primary policy
comparison, seeds". The candidate has no dates, no owner, no fallback and no stop condition,
and the task asks for a main risk with a fallback. What cannot be finished in two days: a
GH200/Qwen3-8B profile; validation of upstream against any GH200 row; a per-layer or per-step
copy model inside upstream; a Qasper sweep with three seeds on top of all of that.

### W7. The two simulators disagree and the candidate leaves it unreconciled (verified)

Admission: upstream reserves the current length and grows; local reserves to the output limit.
The write-up says a2 would not be admitted at cap 138 locally and did not run it. Drafter KV:
shared upstream, private locally (see audit). Item 3 of the candidate then proposes taking
timing from `time_batch` while scheduling upstream. That is a hybrid with two inconsistent
memory models and no defined interface, presented as "use upstream".

## What a superior candidate would do

1. Decide **local replay as the serving simulator of record**, with upstream as a reference
   for allocator semantics only. Every number in the paper comes from `kvdiag`, in Qwen3-8B/GH200
   units, with the 0.64% / 1.90% calibration stated next to it.
2. Port, not adopt: bring three upstream behaviours into `dflash_server.py` as options, each
   checked against the archived upstream traces as golden files: block-granular shared prefixes
   with reference counts (expect IDs 0-127, ref 2), grow-on-demand admission, and
   preempt-newest on a failed growth (expect the 707.0 ms and 472.7 ms failures on the
   `two_shared` trace in block terms). That turns the half-day evaluation into a regression test
   and resolves W7.
3. Add the placement hook where the variable lives: prefix tier chosen per document at
   scheduling boundaries by a policy function (retain-A, retain-B, active-question count,
   progress-aware, constant-progress).
4. State the claim boundary: can support relative ordering of placements under a fixed cap with
   supplied acceptance, memory-pressure events, H2D bytes; cannot support absolute multi-request
   throughput, copy-stall attribution, or anything about vLLM fidelity. Say plainly that the
   expected effect (about 3%) is close to calibration error and that a null result is a likely
   and reportable outcome.
5. Give a dated plan and a fallback: forced placements at tight/generous caps by Nov 28 evening
   (already possible), policy plus constant-progress control Nov 29, sweep and freeze Nov 30.
   Fallback if the dynamic policy slips: report the two forced placements and the capacity curve
   only. Reconcile drafter-KV sharing against the pinned DFlash code before either number is used.

## Ratings (1-10)

| Criterion | Score | Reason |
|---|---|---|
| Evidence support | 4 | Numbers reproduce, but they support "upstream has these mechanics on a stand-in", not "use upstream"; criteria met piecewise; one criterion not demonstrated on a verifier batch; DFlash check partly circular |
| Feasibility by Nov 30 | 2 | Needs a hook, a model config, a profile that cannot be obtained, and a copy model, starting a day late |
| Validity of resulting paper claims | 2 | Stand-in units, invented draft time, serial admission-only copy that contradicts the GH200 mechanism, no calibration |
| Risk | 2 | No fallback stated; emulated container, silent-spin hazard, monkeypatched fork, single machine |
| Simplicity | 3 | Described as "use upstream" but is an unspecified hybrid across two inconsistent memory models |
