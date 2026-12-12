# Verdict (judge 2, teaching-staff persona)

Ranking: 1st **Y**, 2nd **X**, 3rd **Z**. Winner: **Y**.

## Scores (1-10)

| Criterion | X | Y | Z |
|---|---|---|---|
| Evidence support | 8 | 9 | 9 |
| Feasibility by Nov 30 | 8 | 7 | 5 |
| Validity of paper claims | 7 | 9 | 5 |
| Risk and fallback | 8 | 8 | 6 |
| Simplicity | 7 | 6 | 6 |
| Total | 38 | 39 | 31 |

## Spot checks

What I ran or read: `kvdiag.dflash_server` on `examples/dflash_server.json` with forced tiers, `kvdiag.dflash_gh200 validate`, `policies.py`, `policy_bench.py`, `docs/llmservingsim_eval.md`, event counts in `results/llmservingsim/*.jsonl`. No Docker, no upstream run.

**X**
- True: `policy_bench.py` default `--n` is 300; it reports `gpu_hit`, `host_hit`, preemptions, deferrals, `kv_load_bytes`, `readmit_recomputed_tokens`; no output is archived.
- True: `policies.py` changes only the GPU (NPU) pool and picks only among unreferenced blocks.
- True: `dflash_server` fixes tiers before its loop (lines 21-35) and reserves to the output limit.
- True: host-minus-resident step cost observed 6.39 ms (8k) and 1.94 ms (16k); modelled 7.48 and 1.12, so +17% and -42%.
- Slightly off: the event log is deleted at line 155, not 154.
- Not confirmed: "the k table reproduces" (356.5 / 486.8 / 509.2 ms). My own reconstruction on the fixture, with a 7.48 ms penalty per host batch, gave 392.0 / 414.5 / 293.3 (k=1) and 414.5 (k=2). The pattern matches (retain-A < retain-B, both-host equals retain-B at k=2), the values do not; the candidate's batch profiles are not stated.
- Validity flaw: "recalled bytes" is listed as a paper item from upstream, but upstream blocks are 131,072 B/token against Qwen3-8B's 147,456.

**Y**
- True: 131,072 B/token upstream (2 MiB per 16-token block) versus 147,456 for Qwen3-8B (`TARGET.kv_bytes_per_token`).
- True: `metric` mode prints mean TTFT in stand-in time; default `--n 300`; `candidate` and `oracle` policies exist.
- True: observed 6.39 / 1.94 ms, modelled 7.48 / 1.13 ms; block-16 step error 0.64% (`docs/dflash_sim.md`).
- True by arithmetic: a 2k prefix is 302 MB, so 0.9 ms at 340 GB/s and 22 ms at 13.5 GB/s.
- Slightly off: line 154 should be 155.
- Not confirmed: the same 486.8 / 509.2 / 356.5 figures and the k=1.85 crossover.
- Hedged, not checkable: "seeds 1-3 were probably used for tuning" (they are the harness default).

**Z**
- True: fixture at 450 MB gives retain-A 369.6 ms, retain-B 369.6 ms, both-host 276.0 ms with zero deferrals (reproduced exactly).
- True: `dflash_two_512.jsonl` has 7 `verify_round` events and no deferral; `two_shared_138.jsonl` has 10 deferrals and 1 preemption and no DFlash events.
- True: penalty 0.21 ms/layer at 8k and 0.03 at 16k; a deferral costs about 94 ms (369.6 - 276.0).
- Omission: it says "no new upstream code" and never mentions `policies.py` / `policy_bench.py`, which are already committed and are the cheapest route to a policy comparison.

## Per-candidate assessment

**Z** has accurate facts but the weakest plan. It puts every paper number on `dflash_server`, which needs three new pieces in two days (host penalty in batch profiles, a four-request fixture, a dynamic-tier policy with promotion copies). Its headline items, "throughput vs KV cap" and "placement ordering under a fixed cap", rest on batch-two timing that was never measured. Its own main risk is that all-host still wins and the policy has nothing to decide, so the likely outcome is new code and a null result.

**X** is the leanest plan that uses what already exists. The gate is concrete and it includes a useful sanity check (oracle hit ratio at least as high as the others). Weaknesses: it reports upstream byte counts for a stand-in model, runs the gate and sweep on the default seeds, and says `dflash_server` produces no paper number while relying on it for the fallback.

**Y** is X with three corrections that matter for a presentation: no upstream time or byte is reported, the sweep uses fresh seeds, and the forced-placement k region is already scheduled as an appendix, so the fallback is built rather than improvised. It costs more work on Nov 29 (`--shift`, the `candidate` policy, the k region).

## Winner: Y

Y and X share the same sound split: upstream counts which prefix tokens are on the GPU, `kvdiag` prices one batch-one step or one recall, and nobody claims multi-request milliseconds. That split uses a harness that is already committed, so the remaining work is mostly running sweeps, and the claims list is honest about what stand-in timing cannot support. Y wins over X because its claims survive questioning: it excludes upstream bytes (X would present recall bytes computed at the wrong bytes per token), it holds out seeds, and its fallback is produced on the normal schedule. Y's extra scope is the risk; if Nov 29 runs late, `--shift` and the k-region appendix should be dropped first, which reduces it to X's plan with Y's corrections. Z loses because it needs the most new code before the freeze and its central claims depend on an unmeasured batch-two cost.

## Caveats on this verdict

- The runtime of a 600-request `policy_bench.py` run is unknown to all three candidates and to me; the harness timeout is 1500 s per run and the container runs under amd64 emulation. The X/Y sweep (caps x policies x 3 seeds x 2 host settings x 3 rates) may not fit in a morning.
- I could not confirm the 486.8 / 509.2 / 356.5 ms figures that X and Y both cite.
