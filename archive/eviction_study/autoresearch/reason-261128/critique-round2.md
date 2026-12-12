# Critique of candidate-A-round2 (round 2)

Checks were run on November 28 from the repo root with `PYTHONPATH=. .venv/bin/python`. No file
other than this one was edited and Docker was not touched. Each weakness is marked **verified** (I
ran or computed it) or **argument only**.

Disclosure: I opened `examples/llmservingsim/policy_bench.py`, which is not on the task's evidence
list. It is reported separately at the end and no rating depends on it.

## Factual claims checked

| Candidate claim | Result |
|---|---|
| Fixture at 450 MB: retain-A and retain-B 369.6 ms, both-host 276.0 ms, zero deferrals | Reproduced exactly (`serve()` on `examples/dflash_server.json` with tiers swapped) |
| 0.64% block-16 calibration error | Reproduced (`dflash_gh200 validate`, mean of the 12 block-16 rows) |
| Penalty 0.21 ms/layer at 8k, 0.03 at 16k, fitted at 18 resident layers | Reproduced: 0.2078 and 0.0312 |
| "at most 7.5 ms per host batch" | 36 × 0.2078 = 7.48 ms. Correct at 8k only |
| Four criteria never shown together | Correct. Event tallies: `dflash_two_512` has 7 `verify_round`, no deferral or preemption; `two_shared_138` has 1 `preempt`, 10 `admission_deferred`, no `verify_round`; the `evict_recall` logs have neither |
| 7/7 rounds match | Correct (`logs/llmservingsim/compare_dflash.txt`) |
| "a deferral costs about 94 ms" | **Misleading.** 94 ms is 369.6 − 276.0, the whole-run gap on the synthetic fixture (assumed 8/10 ms draft, 0.9/1.1 ms layers), set against a fitted GH200 number. See weakness 1 |
| 400-word limit | `wc -w` gives 405 |

No outright false claim about either simulator. The 94 ms figure is the one number used out of
context.

## Weaknesses

### 1. The named main risk is the wrong one; the placement ordering is set by an unmeasured batch-two factor (verified)

I applied the candidate's step 1 (fitted batch-one profile, `per_copied_layer_ms` added to layers
with host bytes) to the existing fixture and set the batch-two profile to k × batch-one. The
archive has no batch-two row (`sweep_8k.jsonl` and `sweep_16k.jsonl` are single-prompt runs), so k
is a free parameter.

Elapsed ms at 450 MB, 8k fit:

| k | retain-B (A host) | retain-A (B host) | both host |
|---|---|---|---|
| 1.0 | 509.2 | 486.8 | 356.5 |
| 1.2 | 509.2 | 486.8 | 387.0 |
| 1.5 | 509.2 | 486.8 | 432.8 |
| 2.0 | 509.2 | 486.8 | 509.2 |

The both-host advantage runs from 130 ms at k = 1 to a loss at k = 2. "All-host wins" is therefore
not a GH200 result that the fallback can report. It is a restatement of whichever k was assumed.
The candidate lists batch-two timing under "not supported" but then builds both the main risk and
the fallback on it. The real main risk is that every ordering in the paper is a function of k and
of the acceptance input (weakness 4), neither of which is measured.

### 2. The bridge rests on a calibration that does not cover the experiment's batch sizes or context lengths (verified)

- Batch size. All calibration rows are batch one. Step 2 is a four-request fixture, so batch
  profiles for 2 (and 3, 4 if `max_batch` rises) are assumed (`dflash_server.py:111` requires one
  per batch size).
- Context length. Calibration prompts are 7,242–8,064 and 15,892–16,528 tokens. The fixture prefix
  is 2,048 tokens (`examples/dflash_server.json:9`), as is upstream's `two_shared`. `fit` accepts
  only 8 or 16 (`dflash_gh200.py:163`). The experiment sits 4–8× below the calibrated range.
- The penalty is not stable across the two points that do exist. It falls 6.7× from 8k to 16k,
  the wrong direction for a per-byte cost. The three 16k training samples are about 0, 0.031 and
  0.042 ms, so its sign is barely established. `final_presentation_plan.md:68` already says the
  eager loop can hide transfers behind CPU overhead.
- The 0.64% figure is step-time error. The quantity the experiment depends on is host minus
  resident. On held-out block-16 rows the observed all-host cost is 6.39 ms at 8k and 1.94 ms at
  16k; the model gives 7.48 and 1.12, errors of +17% and −42% on the delta.
- With the 16k fit, retain-A and retain-B differ by 3.4 ms in 510 (0.66%), below the model's own
  1.15% error at 16k with zero resident layers. Step 1's test "retain-A ≠ retain-B" passes
  arithmetically and means nothing at that context.

The candidate concedes "not a robust host cost" and still routes every policy result through it.

### 3. The discarded upstream allocator changes the headline capacity curve, and the check that would show it is scheduled after the freeze (verified)

I ran step 4 now: `two_shared` in `dflash_server` (block size 1, prefix on GPU, caps in 16-token
Qwen blocks, stand-in step times).

| Cap (blocks) | Local: deferrals / joint batches / a2 finish | Upstream: deferrals / a2 finish |
|---|---|---|
| 512 | 0 / 37 / 1104 ms | 0 / 1066 ms |
| 138 | 37 / 0 / 1435 ms | 10 / 1189 ms |
| 135 | 37 / 0 / 1435 ms | 30 / 1416 ms |
| 133 | error: a1 cannot fit alone | runs |

The local server gives the identical fully serialised run at every cap from 134 to 138 and an
error at 133. Upstream admits a2, runs joint batches and preempts once. At 138 the slowdown
against the generous cap is +30% locally and +11.5% upstream. The times use my stand-in profile;
the zero joint batches and the cap-insensitivity do not depend on timing.

"Throughput vs KV cap" is the first row of the candidate's source table and comes from
reserve-to-limit FCFS with no preemption. The candidate makes this comparison "non-blocking" on
November 29, after step 3 freezes, so the disagreement surfaces when nothing can be done. It also
contradicts the supported claim "agreeing with a vLLM-style scheduler", which holds for round
accounting only. The comparison took minutes and belongs first.

### 4. Step 3 is the whole contribution compressed into one day on a server with static tiers, and the policy's input does not exist (code reading verified; consequence argument only)

- `dflash_server.py:21-35` computes resident bytes and staging once before the loop, and line 55
  checks feasibility against that constant. Per-boundary tier changes need reworked accounting,
  staging and the feasibility error. Demotion is unspecified; `dflash_sim.md:16` puts migration
  and D2H write-back outside the model.
- The promotion copy for a 2,048-token prefix is 302 MB, 0.89 ms at 340 GB/s, under 2% of one
  51 ms step. Charging it changes nothing, so the policy reduces to a memory-packing rule.
- No per-round acceptance capture exists (`dflash_sim.md:57`: "A real GH200 capture is pending").
  The progress-aware versus constant-progress comparison therefore measures the synthetic sequence
  generator. With independent per-token acceptance, recent progress carries no information about
  future rounds and the two rules cannot differ except by noise.
- Step 5 needs a workload builder, frozen seeds and a sweep runner. None is in the build order.
- Step 1 alone is small (my version was a ten-line wrapper). The schedule risk is step 3 and
  step 5.

### 5. The fallback contradicts the "not supported" list and shows little at fixture scale (verified)

The fallback is a "labelled 13.5 GB/s projection"; L40S serving is listed as unsupported. The
projection combines GH200 compute times with the L40S link. Using `time_batch` with the 8k
block-16 fit, a 2,048-token host prefix at 13.5 GB/s adds 1.16 ms of wait (50.93 → 52.09 ms,
2.3%). At 8,192 tokens it adds 64.5 ms. At the fixture's prefix length the fallback figure is
nearly flat.

## Outside the task's evidence list

`examples/llmservingsim/policy_bench.py` drives upstream with selectable eviction policies, a
300-request Zipf document workload, sampled DFlash rounds and `nvlink`/`pcie` host links. If it
runs, the eval's "placement hook" gap is partly closed and "no new upstream code" discards more
than the candidate assumes. I did not run it and there is no archived output under
`results/llmservingsim/`, so this is unverified.

## What a superior candidate would do

1. Run the `two_shared` comparison first and choose the admission rule deliberately: port
   grow-by-block plus preempt-newest into `dflash_server`, or report both rules as a sensitivity.
2. Make batch scaling k and the host penalty explicit swept parameters. Report placement ordering
   as a region (for example "all-host wins for k below about 2 at 8k") rather than point
   throughput.
3. Quote the host cost as the observed bracket (1.94–6.39 ms per step, block 16) with the delta
   error, not the 0.64% step error.
4. Make forced placements, the cap curve and the sensitivity map the committed deliverable. Give
   the dynamic policy a cut-off at noon on November 29 rather than the evening.
5. Name the acceptance input as the main validity risk and state what structure the synthetic
   generator plants.
6. Drop the 13.5 GB/s projection or present it only at prefix lengths where the copy binds.

## Ratings (1–10)

| Criterion | Score | Reason |
|---|---|---|
| Evidence support | 6 | Quoted numbers reproduce; the 94 ms figure is used out of context and the delta error is not examined |
| Feasibility by Nov 30 | 4 | Steps 1–2 are small; step 3 and the sweep infrastructure are not credible in the time for one person |
| Validity of resulting paper claims | 3 | Ordering depends on unmeasured k, on a penalty with 17–42% delta error outside its range, and on an admission rule upstream contradicts |
| Risk and fallback | 3 | Wrong main risk; fallback contradicts its own exclusions and is flat at fixture scale |
| Simplicity | 6 | Clean split by unit and no upstream build work, but the dynamic policy adds the most complex piece last |
