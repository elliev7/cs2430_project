# Candidate AB (round 2 synthesis)

**Decision: hybrid, split by question.** Upstream counts *which prefix tokens are on the GPU at admission*. `kvdiag` prices *one batch-one verifier step or one recall*. Neither produces multi-request milliseconds.

**Checked in the repo.**
- `dflash_server` cannot rank placements. Tiers are static. With the fitted host penalty charged and batch-two time = k × batch-one, at 450 MB: retain-A 486.8 ms, retain-B 509.2, both-host 356.5 (k=1) to 509.2 (k=2). The order flips near k=1.85; k is unmeasured.
- `policies.py` picks victims only among unreferenced GPU blocks. `policy_bench.py` defaults to `--n 300`, deletes its event log (line 154), and its `metric` mode is TTFT in stand-in time. No output is archived.
- Upstream KV is 131,072 B/token (stand-in); Qwen3-8B is 147,456.
- Host-minus-resident step cost: observed 6.39 ms (8k), 1.94 (16k); modelled 7.48, 1.13.

| Paper item | Source |
|---|---|
| Policy × cap: GPU-hit, host-hit, recomputed token fractions; preemptions; oracle as reference | `policy_bench.py` |
| Step error 0.64%; host cost 1.94–6.39 ms/step | `dflash_gh200 validate` |
| Recall of a 2k prefix: 0.9 ms at 340 GB/s, 22 ms at 13.5; exposed step wait 0/1.2 ms (2k), 0/64 ms (8k) | `time_batch`, 13.5 a labelled projection |
| Round accounting 7/7; allocator table | archived upstream logs |
| Forced placements vs k, as a region (appendix) | `dflash_server` |

**Build order.**
1. Tonight, gate: `policy_bench.py run --policies upstream,lru,candidate,oracle --seeds 11 --n 600`, tight and generous cap. Pass: exit 0, 600 finished, policies identical at the generous cap. Seeds 1–3 were probably used for tuning.
2. Tonight: keep one event log showing the handoff's four criteria together.
3. Nov 29 morning: caps × policies × 3 fresh seeds × host {none, nvlink}, rates 2, 4, 8/s, plus `--shift`.
4. Nov 29 afternoon: validate table, `time_batch` curve, `batch_profiles` from `fit` with penalty, k region.
5. Nov 30: figures, freeze.

Not built: dynamic tiers in `dflash_server`.

**Unsupported.** Qwen3-8B serving throughput or latency, including versus cap; any upstream time or byte; batch >1 step cost; acceptance-aware placement (rounds are i.i.d. 0.85); preemption-victim choice; a running request's prefix on the host under load; L40S serving; hit ratios independent of stand-in service times.

**Main risk.** The gate fails, or policy gaps fall inside seed spread.

**Fallback.** Gate fails: the k region and allocator table become the serving section. Gaps inside noise: report that, with the oracle gap.
