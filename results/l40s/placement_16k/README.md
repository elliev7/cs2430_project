# L40S placement sweep, 16K context

These runs are the data behind Section 3.5 of the final report (Figure 6 and Table 5). They
compare four placements of the target's offloaded KV, all with staged copying
(`copy_prefetch`), in ordinary decoding (block size 1) and DFlash speculative decoding (block
size 16).

Part of the question: where the offloaded verifier KV sits, and whether Pie-style rotation
helps, when a verification step reads host-resident KV over PCIe.

## Setup

- One NVIDIA L40S on an AWS g6e.2xlarge, driver 595.112.07, CUDA 13.2. Pinned host-to-GPU
  bandwidth is 13.5 GB/s (`../linkbench_NVIDIA_L40S.csv`).
- `experiments.run_arms` at commit 60a75a3. `kvoffload/` and `experiments/run_arms.py` have not
  changed on main since.
- The first six prompts of SPEED-Bench `throughput_16k` (15,892 to 16,528 tokens), 256
  generated tokens, greedy decoding, preallocated cache (`--prealloc`).
- Placements (`--resident-mode`): `first` (prefix split), `interleaved`, `rotate_fullcopy` and
  `rotate_writeback`, with R = 9, 18 or 27 of the 36 layers on the GPU (offloaded fraction
  0.74, 0.50 or 0.25) and 2 or 3 buffers (`--num-slots`).
- Each file begins with `all_gpu` rows for the same six prompts and both block sizes, written by
  the same process. `matches_hbm` says whether a run's output equals that baseline's output; it
  is true in all 491 rows.

## Files

| File | Rows | Contents | Used in the report |
| --- | --- | --- | --- |
| `placement_16k.jsonl` | 66 | First attempt, all four placements in one process. It stopped with a CUDA out-of-memory error during `first`, R=27, 2 buffers, block size 16. It holds `first` at R=9 and 18 (2 and 3 buffers, both block sizes) and `first` at R=27, 2 buffers, block size 1. | `first` at R=9 and 18 |
| `placement_16k_first.jsonl` | 36 | `first` at R=27 (2 and 3 buffers, both block sizes), rerun in its own process. | No: R=27 comes from `placement_16k_r27_first.jsonl` |
| `placement_16k_interleaved.jsonl` | 77 | `interleaved` at R=9, 18 and 27, in its own process. It ran out of memory again at R=27, 3 buffers, block size 1, on the sixth prompt, so that configuration has five prompts and R=27, 3 buffers, block size 16 is missing. | R=9 and 18 |
| `placement_16k_rotate_fullcopy.jsonl` | 84 | `rotate_fullcopy` at R=9, 18 and 27, complete, in its own process. | R=9 and 18 |
| `placement_16k_rotate_writeback.jsonl` | 84 | `rotate_writeback` at R=9, 18 and 27, complete, in its own process. | R=9 and 18 |
| `placement_16k_r27_first.jsonl` | 36 | `first` at R=27 only (2 and 3 buffers, both block sizes), run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in its own process. | R=27 |
| `placement_16k_r27_interleaved.jsonl` | 36 | The same for `interleaved`. | R=27 |
| `placement_16k_r27_rotate_fullcopy.jsonl` | 36 | The same for `rotate_fullcopy`. | R=27 |
| `placement_16k_r27_rotate_writeback.jsonl` | 36 | The same for `rotate_writeback`. | R=27 |

The allocator setting makes no measurable difference. Against the earlier R=27 rows, mean time
per token moves by at most 1.6%, for `first` at block size 1, and by 0.1% or less for the
other placements, while the `all_gpu` baseline at block size 1 varies by up to 3.5% between
files.

## Columns used in the report

All rows: `tpot_ms` (decode time per generated token, ms, prefill excluded), `mean_accept`
(tokens committed per verification step; 1 at block size 1), `verify_steps`, `prompt_tokens`,
`kv_bytes_per_token`, `matches_hbm`.

`copy_prefetch` rows also record `resident_layers`, `resident_mode`, `num_slots`,
`offload_fraction` (share of the KV held only in CPU memory), `kv_gpu_bytes` and `kv_host_bytes`
(KV bytes on each side after generation), `staging_slot_bytes` (GPU bytes of staging or spare
buffers), and per verification step `h2d_mb_per_step` (copied to the GPU), `d2h_mb_per_step`
(committed tokens written out), `writeback_mb_per_step` (whole layers written back by
`rotate_writeback`) and `swaps_per_step` (layers fetched into a rotation buffer). MB is 10^6
bytes.

## Rerunning

To reproduce the rows the report uses, run each placement in its own process from the repo
root, here for `interleaved`:

    python -m experiments.run_arms --dataset speed:throughput_16k --max-samples 6 \
        --max-new-tokens 256 --arms all_gpu,copy_prefetch --prealloc --block-sizes 1,16 \
        --resident-mode interleaved --resident-layers 9,18 --num-slots 2,3 \
        --out results/placement_16k_interleaved.jsonl

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_arms \
        --dataset speed:throughput_16k --max-samples 6 --max-new-tokens 256 \
        --arms all_gpu,copy_prefetch --prealloc --block-sizes 1,16 \
        --resident-mode interleaved --resident-layers 27 --num-slots 2,3 \
        --out results/placement_16k_r27_interleaved.jsonl
