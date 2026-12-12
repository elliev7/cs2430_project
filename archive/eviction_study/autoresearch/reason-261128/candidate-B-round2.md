# Candidate B (round 2)

**Decision: hybrid, split by question.** Upstream answers *which prefixes stay on the GPU*; `kvdiag` answers *what a host fetch costs one verifier step*. No simulator produces multi-request milliseconds.

**Checked.**
- `policies.py` overrides `BlockPool.get_new_blocks` for the GPU pool only; `policy_bench.py` reports `gpu_hit`, `host_hit`, recomputed tokens, preemptions, deferrals and `kv_load_bytes`. Default `--n` is 300 (pass `--n 600`). No output is archived and I could not run Docker, so the 10 s runtime is unverified.
- Critique's k table reproduces: both-host 356.5→509.2 ms for k=1→2 against retain-A 486.8. Host-minus-resident error is +17% (8k), −42% (16k).
- `dflash_server` fixes tiers before its loop (lines 21–35) and reserves to the output limit, so caps 134–139 blocks serialise `two_shared` identically.

**Who produces what.**

| Paper item | Source |
|---|---|
| Policy × cap: GPU hit ratio, recomputed tokens, preemptions, recalled bytes; oracle as bound | `policy_bench.py` |
| Step time vs resident layers; host cost 1.94–6.39 ms/step observed | `dflash_gh200 validate`, batch one |
| Exposed copy wait vs prefix length at 340 and 13.5 GB/s (0/1.2 ms at 2k, 0/64 ms at 8k) | `time_batch`, labelled projection |
| Round accounting 7/7 | archived `dflash_two` |

Upstream times appear nowhere. `dflash_server` produces no paper number.

**Build order.**
1. Tonight, gate: `policy_bench.py run --policies upstream,lru,oracle --seeds 1 --n 600`. Pass if exit 0, 600 finished, oracle hit ≥ others, all policies equal at a generous cap.
2. Tonight: keep one event log (`one()` deletes it, line 154) showing sharing, preemption, verifier rounds and `kv_load` together (the handoff's four criteria).
3. Nov 29 morning: caps × policies × 3 seeds × host {none, nvlink}; repeat at rates 2, 4, 8/s.
4. Nov 29 afternoon: `time_batch` curve and validate table.
5. Nov 30: figures, freeze.

Not built: dynamic tiers or grow-and-preempt in `dflash_server`.

**Unsupported claims.** Serving throughput or latency for Qwen3-8B on GH200; throughput vs cap; batch >1 step cost (k unmeasured); acceptance-aware placement (rounds are i.i.d. 0.85); preemption-victim choice (policies see only unreferenced blocks); host-resident KV for a running request under load; L40S serving; hit ratios independent of timing (overlap depends on stand-in service times, hence the rate sweep).

**Main risk.** The gate fails, or policy gaps fall inside seed spread.

**Fallback.** Gate fails: forced placements in `dflash_server` with k swept, reported as a region, plus the archived allocator table. Gaps inside noise: report that with the oracle gap as headroom.
