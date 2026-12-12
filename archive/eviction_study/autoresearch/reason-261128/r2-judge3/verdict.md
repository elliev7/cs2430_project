# Verdict (judge 3: production vLLM engineer, distrusts uncalibrated simulators)

## Spot-checks against the repo

| Candidate | Claim | Result |
|---|---|---|
| X | Fixture at 450 MB gives 369.6 ms (retain-B as shipped), copy wait zero | True. Ran `kvdiag.dflash_server examples/dflash_server.json --kv-budget-mb 450`: elapsed 369.6 ms, `copy_wait_ms` 0.0, 6 deferral events. Retain-A and both-host figures not rerun. |
| X | Four handoff criteria never shown in one trace | True. `docs/llmservingsim_eval.md`: `dflash_two` has rounds and no deferral, `two_shared_*` has deferral/preemption and no DFlash, `evict_recall` has the `kv_load`. |
| X | Upstream times are Llama/RTXPRO6000 stand-ins; running request KV always on GPU | True (eval doc lines 39-40, "A running request's KV is always on the GPU"). |
| X | 0.64% block-16 calibration error; 7/7 rounds | True (`docs/dflash_sim.md` table; `logs/llmservingsim/compare_dflash.txt`). |
| Y, Z | `policies.py` overrides `BlockPool.get_new_blocks` for the GPU pool only; victims only among unreferenced blocks | True (`policies.py` 252-287: non-GPU pools fall through, candidates come from the free queue, pinned block raises). |
| Y, Z | `policy_bench.py` default `--n 300`; deletes event log; no archived output | True, except the `os.remove` is on line 155, not 154 (off by one in both). No policy output in `results/llmservingsim/`. |
| Y | `dflash_server` fixes tiers before its loop (lines 21-35), reserves to output limit | True. |
| Y | Host-minus-resident error +17% / -42% | Consistent with Z's 7.48 vs 6.39 and 1.13 vs 1.94; underlying numbers not rerun. |
| Y | "Critique's k table reproduces" | Refers to a document I was not allowed to read; unverifiable as written. |
| Z | Upstream 131,072 B/token vs Qwen3-8B 147,456 | True. 268,435,456 B / 2048 tokens = 131,072; fixture `fixed_prefix_bytes` 301,989,888 / 2048 = 147,456. |
| Z | Recall of 2k prefix 0.9 ms at 340 GB/s, 22 ms at 13.5 | Arithmetic holds (302 MB / 340.46 GB/s = 0.89 ms; / 13.5 = 22.4 ms). |
| Z | `metric` mode is TTFT in stand-in time | True (`policy_bench.py` line 200 prints mean `ttft_mean`). |

No materially false claim found in any candidate. Only error: the line number 154 (Y and Z).

## Scores (1-10)

| Criterion | X | Y | Z |
|---|---|---|---|
| Evidence support | 8 | 8 | 9 |
| Feasibility by Nov 30 | 5 | 8 | 7 |
| Validity of paper claims | 5 | 6 | 8 |
| Risk and fallback | 7 | 7 | 8 |
| Simplicity | 6 | 8 | 6 |
| Total | 31 | 37 | 38 |

## Per-candidate notes

**X.** Keeps every millisecond in the GH200-calibrated replay, which is the instinct I trust. But the
calibration is batch-one only, and X's headline items (throughput vs cap, placement ordering) are
multi-request numbers that rest on an assumed batch-two cost. Y and Z show the ordering flips near
k = 1.85 with k unmeasured, so X's "placement ordering" claim is not supported by the calibration it
leans on. X also has to write a dynamic-tier policy and a constant-progress control in one day on
code that today has static tiers, and its own stated main risk is that the policy then has nothing
to decide. It ignores the already committed policy harness (three commits). Fallback is honest and
concrete.

**Y.** Smallest plan that uses what exists: the committed harness for counts, kvdiag for batch-one
step cost and a labelled copy projection, no upstream times and no new replay code. Weaknesses: the
gate reuses seed 1, which the tuning history probably touched; the gate omits the project's own
`candidate` policy; "oracle hit >= others" can fail spuriously in a timing-coupled simulator; it
cites a critique document as evidence; it does not flag the 131,072 vs 147,456 byte mismatch, so
"recalled bytes" would be reported in stand-in bytes.

**Z.** Same split as Y with the validity holes closed: fresh seeds, candidate policy in the gate,
`--shift`, upstream bytes explicitly excluded, hit ratios stated as dependent on stand-in service
times, and the kvdiag forced-placement result demoted to an appendix region over k rather than a
ranking. Costs more work on Nov 29 (shift runs, `batch_profiles`, k region), and the gate uses a
single seed. The appendix items are droppable without touching the main result.

## Ranking

1. Z
2. Y
3. X

## Winner: Z

Z is the only candidate where every number that reaches the paper is either measured on the GH200
at batch one, a labelled projection, or a count from a vLLM-style allocator with its dependence on
stand-in service times declared. It refuses the two things I would reject in review: multi-request
milliseconds from a replay calibrated at batch one (X's core deliverable), and upstream bytes or
times presented as Qwen3-8B figures (Y leaves recalled bytes in the table). It runs on a harness
that is already committed rather than on a policy that must be written tomorrow, uses seeds not
exposed to tuning, and its fallback (k region plus the archived allocator table) needs no Docker.
Its extra scope over Y is the main cost; the `--shift` runs and k region should be cut first if
the Nov 29 morning sweep runs long. Caveat that applies to Y and Z alike: nobody has shown the
harness completing a 600-request run in this evidence set, so tonight's gate is the real decision
point.
