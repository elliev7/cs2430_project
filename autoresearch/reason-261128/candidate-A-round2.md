# Candidate AB (round 1 synthesis)

**Decision: hybrid, split by unit.** `kvdiag` produces every number in milliseconds, bytes or tokens/s. Upstream LLMServingSim produces only block and token counts, as a cross-check of mechanics. No new upstream code before the freeze.

**Checked in the repo.**
- The local replay cannot yet run the experiment. Fixture at 450 MB: retain-A and retain-B both 369.6 ms; both-host 276.0 ms with zero deferrals. Host placement costs no time, so all-host wins trivially.
- A's four criteria were never shown together: `dflash_two_512` has verifier rounds without deferral; `two_shared_138` has deferral and preemption without DFlash.
- Upstream times are Llama/RTXPRO6000 stand-ins, and a running request's KV cannot be on the host.

**Division of labour.**

| Paper item | Source |
|---|---|
| Throughput vs KV cap; forced retain-A/B; policy vs constant-progress; H2D bytes; peak KV | `dflash_server` + `dflash_gh200.fit` + `time_batch` |
| Calibration error table (0.64% block-16) | `dflash_gh200 validate` |
| Token-accounting check (7/7 rounds) | archived upstream `dflash_two` |
| Allocator table: blocks 0–127 at ref count 2, first failed allocation, preemption | archived upstream `two_shared_{512,138,135}`, counts only |

**Build order.**
1. Nov 28: generate `batch_profiles` from `fit`, charging `per_copied_layer_ms` on host-tier batches. Tests: retain-A ≠ retain-B, and both-host is slower than all-resident at a generous cap.
2. Nov 28: four-request fixture, forced placements, tight and generous caps.
3. Nov 29: policy picks each document's tier at scheduling boundaries and charges the promotion copy; constant-progress control. Freeze.
4. Nov 29, non-blocking: replay `two_shared` in `dflash_server` at caps equal to 138 and 135 blocks; compare reserve-to-limit deferrals with upstream's grow-and-preempt.
5. Nov 30: caps × policies × three seeds.

**Supported.** Placement ordering under a fixed cap with supplied acceptance; deferral counts; H2D bytes; DFlash round accounting agreeing with a vLLM-style scheduler.

**Not supported.** Absolute multi-request throughput (archive is batch-one; batch-two timing is an assumed sweep); copy-stall attribution; any upstream time; eviction or preemption effects on policy results; L40S serving; a robust host cost (penalty 0.21 ms/layer at 8k, 0.03 at 16k, fitted at 18 resident layers).

**Main risk.** After step 1 all-host still wins on GH200, because a deferral costs about 94 ms against at most 7.5 ms per host batch. The policy then has nothing to decide.

**Fallback.** Report that as the GH200 result, with forced placements, the capacity curve and a labelled 13.5 GB/s projection. If step 3 fails tests by Nov 29 evening, drop the policy.
