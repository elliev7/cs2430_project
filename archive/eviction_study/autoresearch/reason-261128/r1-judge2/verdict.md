# Verdict (judge 2, teaching-staff persona)

Ranking: 1st **X**, 2nd **Z**, 3rd **Y**. Winner: **X**.

## Scores (1-10)

| Criterion | X | Y | Z |
|---|---|---|---|
| Evidence support | 9 | 8 | 9 |
| Feasibility by Nov 30 | 8 | 3 | 8 |
| Validity of paper claims | 8 | 4 | 8 |
| Risk and fallback | 9 | 2 | 6 |
| Simplicity | 7 | 5 | 9 |
| Total | 41 | 22 | 40 |

## Spot checks (run or read against the repo)

No candidate made a claim I found false. What I checked:

**X**
- "Retain-A and retain-B both 369.6 ms; both-host 276.0 ms with zero deferrals" at 450 MB: reproduced by calling `kvdiag.dflash_server.serve` on `examples/dflash_server.json` with the tiers swapped. Exact match (369.6 / 369.6 / 276.0, deferrals 6 / 6 / 0, copy wait 0).
- "A deferral costs about 94 ms against at most 7.5 ms per host batch": 369.6 - 276.0 = 93.6 ms; fitted penalty at 8k block 16 is 0.208 ms/layer x 36 layers = 7.5 ms. Holds.
- "Penalty 0.21 ms/layer at 8k, 0.03 at 16k, fitted at 18 resident layers": `dflash_gh200.fit` returns 0.208 and 0.031 for block 16; the fit uses only `resident_layers == 18`. Holds.
- "`dflash_two_512` has verifier rounds without deferral; `two_shared_138` has deferral and preemption without DFlash": `admission_deferred` count is 0 in `dflash_two_512.jsonl`, 10 in `two_shared_138.jsonl`; a preemption appears in the latter, no `dflash` event. Holds.
- "7/7 rounds": `logs/llmservingsim/compare_dflash.txt` has 7 rows marked ok. Holds.
- 13.5 GB/s L40S figure: present in `docs/gh200_followups.md`.

**Z**
- Same fixture numbers as X, plus "zero copy wait": reproduced.
- "`serve` reads assumed `batch_profiles` and never applies the fitted per-copied-layer penalty": true. `dflash_server.py` line 111 reads `config["batch_profiles"]`; `per_copied_layer_ms` appears only in `dflash_gh200.py`.
- "No eviction, preemption or dynamic policy; static gpu/host tier; bytes, no blocks or ref counts": true on reading the 153-line file.
- "340.46 GB/s", "0.64% mean, 1.75% worst": match `fit` output and `docs/dflash_sim.md`.

**Y**
- "TTFT 86.88 ms vs 13.27 ms resident": `evict_recall_138_None.csv` row a3 shows 86,879,932 ns; `evict_recall_512_*.csv` shows 13,272,198 ns. Holds. (14.32 ms with host tier also matches.)
- "10 / 30 deferral checks": counts of `admission_deferred` in `two_shared_138.jsonl` and `two_shared_135.jsonl` are 10 and 30. Holds.
- `BlockPool.get_new_blocks`, `Scheduler._schedule_running`, `Scheduler.add_done` exist in `~/code/LLMServingSim/serving/core/`.
- Not false but misleading: "the traces show" all four criteria. They were shown in three separate runs on a Llama/RTXPRO6000 stand-in, never together, and the copy-delay run has no DFlash round.

## Per-candidate assessment

**X (hybrid split by unit).** Every time, byte and throughput number comes from `kvdiag`; upstream contributes only already-archived block and token counts. This adds no mandatory work over Z, since the upstream tables come from files already in `results/llmservingsim/`, and the one new comparison (step 4) is marked non-blocking. The build order is dated and each step has a test. Its strongest point is the risk section: using numbers I could reproduce, it predicts that after the timing fix all-host placement will still win on the GH200 (94 ms deferral versus at most 7.5 ms host cost), so the policy may have nothing to decide, and it names what to present in that case. Weaknesses: the allocator table uses a stand-in model with 2 MiB blocks, so it must be labelled as mechanics only; two sources in one paper need careful captions; the Nov 29 policy step is the tight one.

**Z (local replay only).** Same core build plan as X, the simplest setup, honest claim limits, and a correct diagnosis of why the replay cannot run the experiment today. It loses to X on two points. It discards the half-day of upstream evidence that the handoff asked for, leaving "vLLM fidelity" entirely unsupported when an archived 7/7 cross-check is free. Its main risk (differences inside calibration error) is generic; it does not notice that the fixture numbers already imply all-host dominates, which is the likelier outcome. Its fallbacks are reasonable.

**Y (upstream).** Its facts are accurate, but it is the evaluation write-up's decision section restated, not an answer to the task. It gives no dates, no list of supported and unsupported claims, no risk and no fallback. Its own gap list defeats the decision for a Nov 30 freeze: no Qwen3-8B or GH200 timing without running vLLM on a GPU, no eviction hook, and a running request's KV cannot be on the host, which is the experiment's independent variable. Upstream times would be placeholders, so no timing claim would be valid.

## Justification for the winner

X wins because it is the plan most likely to yield something presentable on December 1 whichever way the experiment falls. It keeps the only calibrated timing source (`kvdiag`, 0.64% on held-out block-16 rows) for every number with a unit, costs nothing extra to use the archived upstream runs as a mechanics cross-check, and requires no new upstream code. Its schedule matches Z's, so it is no less feasible, while its risk analysis is the only one grounded in reproduced numbers and it states in advance what the result is if the policy turns out to have nothing to decide: forced placements, the capacity curve and a labelled PCIe projection. Z is a close second and the right choice if the team wants the fewest moving parts. Y cannot be completed by the freeze.
