# Verdict (judge 3: LLM-serving engineer, distrusts uncalibrated simulators)

## Ranking

1. **Label-Z** (41/50) — winner
2. **Label-Y** (39/50)
3. **Label-X** (16/50)

## Scores

| Criterion | X | Y | Z |
|---|---:|---:|---:|
| Evidence support | 7 | 9 | 9 |
| Feasibility by Nov 30 | 2 | 7 | 7 |
| Validity of resulting paper claims | 2 | 7 | 9 |
| Risk and fallback | 1 | 7 | 9 |
| Simplicity | 4 | 9 | 7 |
| **Total** | **16** | **39** | **41** |

## Spot-checks performed

Checked against the repo by running `kvdiag.dflash_server.serve` on `examples/dflash_server.json`
with forced tiers, running `dflash_gh200.fit`, counting event types in
`results/llmservingsim/*.jsonl`, and reading `logs/llmservingsim/compare_dflash.txt`.

**Label-X**
- 7 of 7 rounds match `request_step`; 4 verifier batches, 38 ms draft charge: TRUE (`compare_dflash.txt`).
- 10 / 30 deferral checks and one preemption at caps 138 / 135: TRUE (`two_shared_138.jsonl` has 10 `admission_deferred`, 1 `preempt`; `two_shared_135.jsonl` has 30 and 1).
- `get_new_blocks`, `_schedule_running`, `add_done` exist upstream: TRUE (`block_pool.py:305`, `scheduler.py:213`, `scheduler.py:613`).
- 268,435,456-byte recall: the byte count appears in `evict_recall_138_CPU.jsonl`. The 1.05 ms and the 86.88 / 13.27 ms TTFTs were not independently confirmed; they match the write-up only.
- Headline "the traces show shared allocation, capacity deferral and preemption, a charged DFlash round, and ... a prefix copy delays a batch": MISLEADING. No single run shows them together. `dflash_two_512` has `verify_round` and `draft_charged` events and zero deferrals; `two_shared_138` has deferral and preemption and zero verifier rounds; `evict_recall_138_CPU` has neither.

**Label-Y**
- Retain-A and retain-B both 369.6 ms with zero copy wait at 450 MB; both-host 276.0 ms with zero deferrals: TRUE (reproduced exactly; 6 deferral events in each retain case).
- `serve` reads assumed `batch_profiles` and never applies `per_copied_layer_ms`: TRUE (`dflash_server.py:111-113`; the fixture's profiles are flat 0.9 / 1.1 ms per layer).
- No eviction, preemption or dynamic policy; static tier per document: TRUE (code read in full).
- Penalty 0.21 ms/layer at 8k, 0.03 at 16k, fitted at 18 resident layers: TRUE (`fit` returns 0.2078 and 0.0312; `dflash_gh200.py:76`).
- Calibration error 0.64% mean, 1.75% worst; bandwidth 340.46 GB/s: TRUE (`docs/dflash_sim.md`).

**Label-Z**
- Same fixture numbers as Y: TRUE.
- "Four criteria were never shown together": TRUE (event counts above).
- Deferral costs about 94 ms against at most 7.5 ms per host batch: TRUE (369.6 − 276.0 = 93.6 ms; 36 × 0.2078 = 7.48 ms).
- 7 of 7 token-accounting check and blocks 0–127 at ref count 2: consistent with the archive and write-up.
- Not verified: the 13.5 GB/s figure for the labelled projection has no source in the files I was allowed to read.
- Minor defect: the step-1 test "both-host is slower than all-resident at a generous cap" cannot run on the current fixture. All-resident raises `request a1 cannot fit even when running alone` at 650 MB, so the test needs a larger cap than the fixture's "generous" one.

No candidate states a number that I found to be false. X's lead sentence is the only claim I rate as misleading.

## Per-candidate assessment

**Label-X (upstream only).** Individual facts hold, but the decision does not follow from them. X
itself lists that upstream has no Qwen3-8B entry, no GH200 profile, no width-16 attention profile,
no placement hook, and a profiler that needs vLLM on the GPU. That is an uncalibrated simulator on
a Llama/RTXPRO6000 stand-in with the experiment's independent variable not yet expressible. Any
time it produces is a placeholder, and upstream cannot hold a running request's prefix on the
host, which is the configuration the project measures. X gives no build schedule, no list of
supported and unsupported claims, and no fallback. It is a restatement of the evaluation's
decision section, not an answer to the task.

**Label-Y (local replay only).** Factually the most careful and the simplest. It correctly finds
that the replay cannot yet run the experiment because host placement is free, and schedules the
fix first. Unsupported-claims list is honest about batch-one calibration. Two weaknesses. It
discards the upstream round-accounting and allocator traces, which are the only external check on
the replay's mechanics and cost nothing to cite. And its stated main risk (differences inside
calibration error) misses the more likely failure it had the numbers to see: at 450 MB all-host
finishes in 276.0 ms against 369.6 ms for either retain placement.

**Label-Z (hybrid, split by unit).** Same local build as Y, plus archived upstream runs used for
block and token counts only. The rule "no upstream time appears in the paper" is the right line
for a stand-in model. It names the risk that matters and quantifies it: a deferral costs about
94 ms, a host batch costs at most 7.5 ms, so all-host may dominate and the policy has nothing to
decide. Its fallback turns that into a reportable GH200 result. Costs: a slightly longer table
of responsibilities, one non-blocking comparison step, an unsourced 13.5 GB/s projection, and a
step-1 test that needs a cap above the fixture's 650 MB.

## Winner: Label-Z

Z and Y agree on the part I care about most: every millisecond comes from the replay calibrated
on GH200 measurements, and nothing timed on Llama/RTXPRO6000 reaches the paper. Z wins because it
keeps the one thing upstream has actually demonstrated, vLLM-style block sharing and DFlash round
accounting, as a counts-only cross-check using runs that are already archived, at no build cost
before the freeze. It also identifies the failure most likely to occur, which I confirmed from
the fixture and the fitted penalty: after the host penalty is charged, all-host still beats any
retain placement by roughly 94 ms per avoided deferral, so the policy comparison may be degenerate
on GH200. Y has the same numbers and does not draw that conclusion. X is ruled out: it chooses a
simulator with no timing data for this model or hardware and no hook for the independent
variable, with two days left.
