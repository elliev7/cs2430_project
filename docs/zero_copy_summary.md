# Zero-copy vs copy: simulator comparison at the GH200 bandwidth ratio

Inputs: `results/midterm_{8k,16k}.jsonl` (all-GPU step times and tau per prompt, L40S),
`results/linkbench_NVIDIA_L40S.csv` (13.5 GB/s pinned H2D), Qwen3-8B KV bytes per token, and
`results/layer_times_{8k,16k}.jsonl` (measured c_attn / c_other per layer, prompt and block size,
L40S, `measure_layers.py`, log in `results/runpod_measure.log`).
Outputs: `figs_zc_8k/`, `figs_zc_16k/` (`fig_offload_budget_zc.png`, `tables.md`, `zc_results.json`).
Mechanism figures (`fig_zc_extra.py`): `figs_zc/fig_layer_attn.png` (attention time per layer vs
the in-place read time) and `figs_zc/fig_eta_sweep.png` (per-token time at full offload vs eta,
continuous, with eta* = t / mean c_attn: 0.44 at 8K and 0.48 at 16K for speculative steps; for
ordinary steps eta* is above 1, so zero-copy never hides the read there).
Commands: see the docstring of `simulate.py`. Tests: `python -m pytest test_simulate.py` (23 pass).
eta is the only assumed parameter.

## What was measured

Attention time as a share of the decoder-layer time, mean over the six prompts and 36 layers
(same prompts, same `hbm` arm and the same `dflash_generate` call as the sweep; SDPA attention):

| | ordinary (block 1) | speculative (block 16) |
|---|---|---|
| 8K: c_attn per layer | 0.30 ms (31% of T/L) | 0.83 ms (47%) |
| 16K: c_attn per layer | 0.42 ms (43%) | 1.54 ms (60%) |
| GH200-ratio fetch per layer, eta = 1 / 0.75 / 0.5 | 0.36 / 0.49 / 0.73 ms (8K), 0.74 / 0.99 / 1.48 ms (16K) | same |

The decoder layers account for 83 to 93% of the step; the remainder (drafter, lm_head, sampling)
stays in "other" so that f = 0 reproduces the all-GPU step. Five of 864 layer samples exceed T/L
(isolated outliers, max 1.7 ms) and are clamped to T/L. The pod's whole-step times were 2 to 14%
lower than Ellie's sweep (different driver and torch build); c_attn is used in milliseconds as
measured, against her T, which slightly favours zero-copy at 8K ordinary.

## Where zero-copy beats copy

Nowhere in time, but it ties copy for speculative decoding, and that is the useful result.

| per-token time at full offload, ms | copy GH200 | zero-copy eta=1 | eta=0.75 | eta=0.5 |
|---|---|---|---|---|
| 16K speculative | 49.5 | 49.1 | 49.1 | 49.1 |
| 8K speculative | 28.7 | 28.5 | 28.5 | 28.5 |
| 16K ordinary | 35.4 | 46.4 | 55.3 | 73.1 |
| 8K ordinary | 35.2 | 37.5 | 41.7 | 50.4 |

**Speculative steps: zero-copy ties copy at every eta.** A 16-token verification spends 1.54 ms per
layer in attention at 16K and 0.83 ms at 8K, which exceeds the in-place read time even at eta = 0.5
(1.48 ms and 0.73 ms). The read hides inside the attention call, so no staging buffers and no
lookahead are needed; zero-copy gives the same per-token time with zero staging memory. The
speculative budget at 8K is 0.99 at all three eta values, as for copy. At 16K it is "none" for both
branches, because DFlash at that context is slower than ordinary decoding before any offload.

**Ordinary steps: zero-copy loses.** With one query per step the attention call is 0.30 to 0.42 ms,
below the fetch, so every offloaded layer pays `t/eta - c_attn` in the open. Ordinary budgets at the
GH200 ratio: 0.64 / 0.24 / 0.11 (8K) and 0.15 / 0.08 / 0.04 (16K) for eta = 1 / 0.75 / 0.5,
against 0.99 for copy. Copy keeps the lookahead that ordinary decoding needs.

**Sensitivity to an inflated attention path (attn_scale = 0.5).** Halving c_attn leaves the
speculative tie intact at eta = 1 at both contexts. At eta = 0.75 it costs +1.0 ms per token (8K)
and +3.9 ms (16K); at eta = 0.5 it costs +5.0 ms (8K) and +13.4 ms (16K). So the tie is robust to
a 2x overestimate of c_attn when in-kernel loads reach the copy-engine bandwidth, and degrades
gracefully below that.

## Why: lost lookahead vs. saved buffers

Copy's advantage is lookahead: two fetches start at the verify-to-draft boundary and each later
fetch overlaps the whole previous layer, so it can hide a fetch longer than the attention call.
Zero-copy's advantage is memory: no staging ring, which is 2 layers of KV per sequence, 127 MiB
(16K) or 62 MiB (8K) at B = 1, scaling linearly to 1017 / 500 MiB at B = 8. That is 5.3% of one
sequence's KV, so it does not change the capacity picture on its own. The trade therefore goes
to zero-copy exactly when the attention call is already longer than the read, which the
measurement shows holds for speculative verification and not for ordinary decoding.

## Caveats

- Zero-copy on PCIe is reported in `tables.md` as UNVALIDATED: no in-kernel host-read measurement
  exists on this box.
- The copy branch is `analyze.pipeline_step`, imported unchanged; it reproduces the 24 measured
  configurations with mean error 1.3% (16K) and 3.2% (8K), as before.
- c_attn includes the GQA cache expansion that the SDPA path performs; the attn_scale = 0.5 rows
  bound the effect of that inflation.
