# Candidate (round 1 incumbent)

This is the decision currently recorded in `docs/llmservingsim_eval.md` (section "Decision").

By the handoff's test, use upstream LLMServingSim for the serving experiment: the traces show
shared allocation, capacity deferral and preemption, a charged DFlash round, and the point where a
prefix copy delays a batch.

What it still needs before it can produce results:

1. **Placement hook.** The experiment's variable is which document's prefix stays on the GPU.
   Upstream evicts in free-list order and preempts the newest running request. A policy needs an
   override of `BlockPool.get_new_blocks` (victim choice among unreferenced cached blocks) and
   possibly of the preemption victim in `Scheduler._schedule_running`. Per-round committed tokens
   are available in `Scheduler.add_done`.
2. **Timing.** There is no Qwen3-8B catalog entry, no GH200 hardware profile, and no width-16
   attention profile. Upstream's profiler needs vLLM on the GPU. Without it, upstream gives
   scheduling and memory behaviour with placeholder times.
3. **Copy model.** Serial, admission-only recall at a configured bandwidth. If the claim depends
   on overlap or on per-step fetches, that timing has to come from `kvdiag.dflash_sim.time_batch`.

Reusable regardless: the block pool and tiered manager, the vLLM-style scheduler, and the request
trace format with token IDs.

Supporting claims made in the write-up (all on a stand-in model, Llama-3.1-8B on RTXPRO6000):

- Two requests sharing a 2048-token document share blocks 0-127 with ref count 2 at caps of 512,
  138 and 135 blocks; tight caps cause a failed one-block allocation, preemption of the second
  request, and 10 / 30 deferral checks.
- With `--num-speculative-tokens 15` and four runtime wrappers, upstream's rounds match the local
  replay's `request_step` on all 7 rounds; draft time is charged once per verifier batch.
- An evicted prefix recalled from the host tier costs one serial `kv_load` row at admission
  (1.05 ms for 256 MiB at 256 GB/s); without a host tier the prefix is recomputed (TTFT 86.88 ms
  vs 13.27 ms resident).
