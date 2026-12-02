# Verdict (r2-judge1)

Persona: systems-conference reviewer; the test is whether each number that would appear in the paper can be defended.

## Ranking

1. **Label-X** (40/50) — winner
2. **Label-Z** (38/50)
3. **Label-Y** (33/50)

## Scores

| Criterion | X | Y | Z |
|---|---|---|---|
| Evidence support | 9 | 9 | 9 |
| Feasibility by Nov 30 | 7 | 5 | 7 |
| Validity of resulting paper claims | 9 | 5 | 7 |
| Risk and fallback | 8 | 7 | 7 |
| Simplicity | 7 | 7 | 8 |
| Total | 40 | 33 | 38 |

## Spot-checks

I read the listed evidence and ran the local CPU replay (`kvdiag`) read-only; no Docker, no upstream run.

Shared by X and Z:
- k table: reproduced exactly with the 8k block-16 fit, penalty charged on host batches, batch-two = k x batch-one, 450 MB: retain-A 486.8 ms, retain-B 509.2, both-host 356.5 (k=1), 486.3 (k=1.85), 509.2 (k=2). The retain-A crossover is near k=1.85. True. (With the 16k fit the numbers are 509.8 / 513.2 / 346.4–513.2; neither candidate says the table is the 8k fit.)
- Host-minus-resident step cost: observed 57.40-51.01 = 6.39 ms (8k) and 57.39-55.45 = 1.94 (16k); modelled 7.48 and 1.12. True (X prints 1.13, a rounding difference). Z's +17% / -42% follow.
- Recall of 2k prefix: 0.89 ms at 340.46 GB/s, 22.4 ms at 13.5. Exposed wait from `time_batch` with the 8k profile: 0 / 1.16 ms at 2k, 0 / 64.45 ms at 8k. True.
- `policy_bench.py` default `--n 300`: true (line 169). `metric` mode is mean TTFT: true (line 200).
- Event log deleted "line 154": the `os.remove` is on line 155. Off by one in both; immaterial.
- Policies see only unreferenced GPU blocks: true (`policies.py` docstring, `ref_cnt != 0` raises; `_is_gpu` gate).
- Upstream 131,072 B/token vs Qwen3-8B 147,456: true (`BLOCK_BYTES` arithmetic; `TARGET.kv_bytes_per_token`). Only X states it.
- Acceptance i.i.d. 0.85: true (`policy_bench.py` line 63).
- No policy output archived: true (`results/llmservingsim/` has no `policies/`).

Z only:
- Tiers fixed at lines 21–35 of `dflash_server.py`, reserve to output limit: true.
- "Caps 134–139 blocks serialise `two_shared` identically": consistent with the eval doc's arithmetic (a1 holds 134, a2 needs 6) but I did not run it. Unverified.

Y only:
- Fixture at 450 MB: retain-A 369.6 ms, retain-B 369.6 ms (6 deferral events each), both-host 276.0 ms with zero deferrals. Reproduced exactly.
- `dflash_two_512` has `verify_round` events and no deferral; `two_shared_138` has `preempt` and `admission_deferred` and no verifier rounds: true by event counts in the archived JSONL. The eval doc's "all four criteria demonstrated" is across separate traces, as Y says.
- Fitted penalty 0.21 ms/layer (8k), 0.03 (16k), at 18 resident layers: reproduced (0.208, 0.031).
- Deferral cost about 94 ms: 369.6-276.0 = 93.6. True.

No candidate made a claim I found false. The only inaccuracy is the line number 154 (actual 155) in X and Z.

## Per-candidate assessment

**Label-X.** Every paper item is a count from upstream or a batch-one number from `kvdiag`, and the unsupported list is the most complete of the three: it excludes any upstream time or byte, and it names the 131,072 vs 147,456 B/token mismatch that makes upstream byte totals wrong for Qwen3-8B. It treats the oracle as a reference, not a bound, which is the defensible wording given that policies cannot touch pinned blocks or preemption. It is the only one to flag that seeds 1–3 are the defaults the candidate policy was iterated on and to move to fresh seeds; that is an inference ("probably"), but the docstring in `policies.py` ("the policy the autoresearch loop iterates on") and the default `--seeds 1,2,3` support it. The gate includes `candidate`, so the path the paper depends on is tested tonight. Weaknesses: the k region adds a second deliverable; the sweep (caps x 4 policies x 3 seeds x 2 hosts x 3 rates plus shift) has unknown runtime under amd64 emulation; the k table's 8k basis is not stated.

**Label-Z.** Same architecture and the same verified facts, slightly simpler (no `dflash_server` number in the paper). It is honest that the benchmark runtime is unverified. It is weaker on defensibility in three places: it lists "recalled bytes" as a paper item without noting they are stand-in bytes; it calls the oracle a "bound" and gates on "oracle hit >= others", which can fail on a single seed for reasons unrelated to a bug; and its gate runs seed 1 without `candidate`, so the tuned-seed problem and the candidate code path are both untested. Its step 3 does not say which seeds.

**Label-Y.** Its diagnosis is correct and verified: the local replay today cannot rank placements, and all-host wins trivially. Its risk statement is the most candid of the three. But the plan puts every millisecond and tokens/s number on `dflash_server`, whose batch-two timing is assumed and whose prefill is supplied, then lists "throughput vs KV cap" as a paper item while listing absolute multi-request throughput as unsupported. The k reproduction shows the forced-placement ordering depends on an unmeasured parameter. It also requires writing and testing dynamic tiering plus a policy in about a day and a half, and it does not use the eviction harness that already exists (`policies.py`, `policy_bench.py`). Its likely outcome, by its own account, is the fallback.

## Winner: Label-X

X and Z choose the same split, and both are right to keep serving milliseconds out of the paper: the reproduced k table shows the local replay's placement ordering flips on a parameter nobody measured, and upstream's times are Llama/RTX stand-ins. X wins on the criterion I weight most. Each number it would print has a stated source and a stated limit: hit fractions as allocator counts with a rate sweep to expose their dependence on stand-in service times, batch-one step costs with the observed-versus-modelled gap shown, the 13.5 GB/s curve labelled as projection, and the forced-placement result presented as a region in k. It closes three holes Z leaves open (stand-in byte size, oracle described as a bound, evaluation on seeds the policy was probably tuned on) at the cost of a modestly longer build list. Y's facts are sound but its headline figure is the one a reviewer would reject.

## Caveats on this judgment

- Nobody, including me, has run `policy_bench.py`; its runtime and correctness at `--n 600` are unknown. X and Z both depend on tonight's gate.
- Z's 134–139 block claim was not run.
