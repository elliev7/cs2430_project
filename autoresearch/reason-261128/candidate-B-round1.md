# Candidate B (round 1)

**Decision: local replay only.** Every number in the paper comes from `kvdiag`. Upstream LLMServingSim produces no number; it is cited once as a vLLM-style reference.

**Why not upstream.** Its criteria were met in separate stand-in runs, and it cannot express per-step host fetches or GH200 timing by November 30.

**What the local replay has today (checked in code).**
- `dflash_server.serve`: FCFS continuous batching, per-document prefix stored once (bytes, no blocks or reference counts), deferral of fresh arrivals under a byte cap, static `gpu`/`host` tier per document.
- It lacks eviction, preemption and any dynamic policy.
- It does not yet run the experiment. On the fixture at 450 MB, retain-A and retain-B both finish in 369.6 ms with zero copy wait; both-host finishes in 276.0 ms with no deferrals. A host prefix costs no time, because `serve` reads assumed `batch_profiles` and never applies the fitted per-copied-layer penalty in `dflash_gh200.fit`.

**Responsibilities.**
- `dflash_gh200.fit`: step timing (draft, 36 layer times, 340.46 GB/s, offload penalty).
- `dflash_sim.time_batch`: copy/verify overlap per batch.
- `dflash_server`: admission, cap, placement, throughput and queue numbers.

**Build order.**
1. Nov 28: generate `batch_profiles` from `fit`, adding the penalty for host-tier batches (about 30 lines). Test that retain-A and retain-B now differ in elapsed time.
2. Nov 28 evening: forced placements, four-request fixture, tight and generous caps.
3. Nov 29: policy function choosing each document's tier at scheduling boundaries, charging a host-to-GPU promotion copy; constant-progress control (about 80 lines plus tests). Freeze.
4. Nov 30: caps × policies × three seeds.

Not built: block reference counts, grow-on-demand, preemption. Reserve-to-limit admission stays.

**Claims supported.** Ordering of placements under a fixed cap with supplied acceptance; deferral counts; peak KV; H2D bytes.

**Claims not supported.**
- Absolute multi-request throughput: the archive is batch-one, so batch-two timing is an assumed scaling, reported as a sensitivity sweep.
- Copy-stall attribution, vLLM fidelity, L40S serving.
- Robust placement cost: the penalty is 0.21 ms/layer at 8k and 0.03 at 16k, fitted at 18 resident layers only.
- Drafter KV is private per request; sharing is unreconciled.

**Main risk.** Placement differences fall inside calibration error (0.64% mean, 1.75% worst) or flip with the batch-two assumption.

**Fallback.** If step 3 is not passing tests by Nov 29 evening, report forced placements and the capacity curve. If orderings flip in the sensitivity sweep, report memory, deferral and H2D results with timing as a null result.
