# Verdict, r1-judge1

Persona: systems-conference reviewer; the test is whether each number the paper would print can be defended.

## Spot checks run

| Claim | Made by | Check | Result |
|---|---|---|---|
| Fixture at 450 MB: retain-A and retain-B both 369.6 ms, zero copy wait; both-host 276.0 ms, zero deferrals | X, Y | Ran `kvdiag.dflash_server.serve` on `examples/dflash_server.json` with forced tiers | True. Retain-A/B: 369.6 ms, 6 deferral events each. Both-host: 276.0 ms, 0 deferrals. Copy wait 0.0 everywhere |
| `serve` reads assumed `batch_profiles`, never applies the fitted per-copied-layer penalty | X, Y | Read `dflash_server.py` lines 111-113 | True. Timing comes only from `config["batch_profiles"]` |
| No eviction, preemption or dynamic policy; bytes, not blocks or ref counts | X | Read `dflash_server.py` | True |
| Calibration error 0.64% mean, 1.75% worst (block-16) | X, Y | Ran `dflash_gh200.validate()` | True: 0.636% mean, 1.753% max over 12 block-16 rows |
| Penalty 0.21 ms/layer at 8k, 0.03 at 16k, fitted at 18 resident layers | X, Y | Ran `fit(8,16)` and `fit(16,16)`; read line 76 | True: 0.2078 and 0.0312; fit filters `resident_layers == 18` |
| The four handoff criteria were never shown in one run | Y | Counted event types in `results/llmservingsim/*.jsonl` | True. `dflash_two_512`: 7 `verify_round`, 4 `draft_charged`, no deferral or preemption. `two_shared_138`: 10 `admission_deferred`, 1 `preempt`, no verifier rounds |
| A deferral costs about 94 ms against at most 7.5 ms per host batch | Y | 369.6 - 276.0 = 93.6 ms; 36 x 0.2078 = 7.48 ms | True as arithmetic. The 94 ms is from the synthetic fixture's assumed batch times, so it is an estimate |
| Blocks 0-127 at ref count 2; 10 / 30 deferral checks at caps 138 / 135; 7/7 rounds match | Y, Z | Event counts and `logs/llmservingsim/compare_dflash.txt` | True |
| "By the handoff's test, use upstream" | Z | Handoff step 4 plus the event counts above | Misleading. Each criterion was shown in a different stand-in run, never together, and the copy case (`evict_recall`) is admission-only serial recall, not a verifier-batch fetch |

No candidate states a number I found to be wrong. Z's headline conclusion is the one claim that does not survive the check.

## Scores (1-10)

| Criterion | X (local only) | Y (hybrid by unit) | Z (upstream) |
|---|---|---|---|
| Evidence support | 9 | 9 | 5 |
| Feasibility by Nov 30 | 8 | 7 | 2 |
| Validity of paper claims | 8 | 9 | 3 |
| Risk and fallback | 6 | 9 | 1 |
| Simplicity | 9 | 7 | 4 |
| Total | 40 | 41 | 15 |

## Per-candidate notes

**X.** Accurate and the simplest. Its supported and unsupported claim lists are honest, including the batch-two assumption and the weak penalty fit. Its weakness is the risk analysis. It reports that both-host finishes in 276.0 ms without deferrals but does not draw the consequence: once the penalty is charged, all-host probably still wins, since a deferral costs far more than the host penalty. Its step-1 test (retain-A differs from retain-B) would pass while the experiment remains degenerate. It also discards the archived upstream allocator evidence, leaving no independent check on the replay's token accounting.

**Y.** Same core build as X, with two additions that matter to a reviewer. First, it names the real threat to the result (deferral about 94 ms against at most 7.5 ms per host batch, so the policy may have nothing to decide) and has a fallback for it. Second, it uses upstream only for unit-free counts (blocks, ref counts, round accounting) from runs already archived, which are defensible on a stand-in model, and explicitly bars any upstream time. Costs: a wider claims table to keep straight, a non-blocking step 4 that may be dropped, and a "13.5 GB/s projection" in the fallback that sits awkwardly beside "L40S serving not supported"; it must be labelled as a bandwidth sensitivity, not an L40S result.

**Z.** A restatement of the write-up's decision section. Its listed facts are true, but it selects upstream while conceding there is no Qwen3-8B entry, no GH200 profile, no width-16 attention profile, no eviction-policy hook and no per-step host fetch. Upstream's profiler needs vLLM on the GPU, which is not available before the freeze. It gives no dated build order, no supported or unsupported claims, no risk and no fallback, so it does not answer the task. Every time it would print is a Llama/RTXPRO6000 number.

## Ranking

1. Y
2. X
3. Z

## Winner: Y

Y and X agree on where every millisecond, byte and tokens/s figure comes from, and both are checked against the code. Y wins because it is the only candidate that identifies the failure most likely to embarrass the paper: on the current fixture, putting both prefixes on the host is fastest and avoids all deferrals, and the fitted penalty (at most about 7.5 ms per batch) is small against a deferral (about 94 ms), so the placement policy may be vacuous on GH200. Y tests for this in step 1 and has a reportable fallback. Its use of upstream is limited to archived block and token counts, which hold on a stand-in model, and adds an independent cross-check of DFlash round accounting at no build cost. X is a close second and should be the fallback shape if step 4 or the allocator table costs time. Z is not executable by November 30 and would produce no defensible timing.
