# Zero-copy vs copy: simulator comparison at the GH200 bandwidth ratio

Inputs: `results/midterm_{8k,16k}.jsonl` (all-GPU step times and tau per prompt),
`results/linkbench_NVIDIA_L40S.csv` (13.5 GB/s pinned H2D), Qwen3-8B KV bytes per token.
Outputs: `figs_zc_8k/`, `figs_zc_16k/` (`fig_offload_budget_zc.png`, `tables.md`, `zc_results.json`).
Commands: see the docstring of `simulate.py`. Tests: `python -m pytest test_simulate.py` (22 pass).

**Status of c_attn.** `measure_layers.py` has not run on the GPU yet (needs the L40S; its hook
mechanics and output schema are verified by a CPU smoke test on the tiny model, and the simulator's
measured-input path is covered by `test_simulate.py`). The numbers below use
the labelled PLACEHOLDER: the HBM-roofline time to read one layer's KV once (0.077 ms at 16K,
0.037 ms at 8K), which is a lower bound on the real attention time and therefore the pessimistic
case for zero-copy. Re-run `simulate.py --layer-times results/layer_times_{8k,16k}.jsonl` once the
measurement exists; nothing else changes. eta is the only assumed parameter.

## Where zero-copy beats copy

Nowhere, under the placeholder. At the GH200 ratio the copy branch hides the whole fetch at every
offloaded fraction for ordinary decoding (budget 0.99 at both contexts), because the per-layer fetch
(0.74 ms at 16K, 0.36 ms at 8K) is shorter than the per-layer compute (0.96 ms) and the two-slot
ring plus the boundary prefetch keep one fetch ahead. Zero-copy gives up that lookahead: every
offloaded layer pays `t/eta - c_attn` in the open, and with the placeholder c_attn that is almost
the full fetch.

| per-token time at full offload, ms | copy GH200 | zero-copy eta=1 | eta=0.75 | eta=0.5 |
|---|---|---|---|---|
| 16K ordinary | 35.4 | 58.6 | 67.5 | 85.3 |
| 16K speculative | 49.5 | 61.9 | 66.7 | 76.2 |
| 8K ordinary | 35.2 | 46.6 | 51.0 | 59.8 |
| 8K speculative | 28.7 | 33.8 | 35.8 | 39.7 |

Ordinary offload budgets for zero-copy at the GH200 ratio: 0.07 / 0.05 / 0.03 (16K) and
0.15 / 0.11 / 0.07 (8K) for eta = 1 / 0.75 / 0.5, against 0.99 for copy. Speculative at 8K keeps a
0.99 budget down to eta = 0.75 (0.71 at eta = 0.5) only because speculative decoding is already
faster than the ordinary baseline there, so it has slack to spend. The attention-scale knob (0.5)
moves nothing by more than 1.5 ms per token, because the placeholder c_attn is already small.

## What it would take for zero-copy to win

Zero-copy's fetch is hidden only inside the attention call, so it breaks even per layer when
`c_attn >= t/eta`. At eta = 1 that means attention must be at least 0.74 ms of the 0.96 ms ordinary
layer at 16K (77% of layer time), or 0.36 of 0.97 ms at 8K (37%). For speculative steps the layer
budget is larger (2.54 ms at 16K, 1.75 ms at 8K), so the required share drops to 29% and 21%. A
16-query verification over a 16K context on the HF attention path could plausibly reach that, which
is exactly why `measure_layers.py` has to run before this comparison is quoted. If the measured
share is below those thresholds, zero-copy loses at every eta; if above, zero-copy matches copy on
time while using no staging memory.

## What zero-copy saves

Staging memory in the copy branch is two layers of KV per sequence: 127 MiB at 16K and 62 MiB at
8K for B = 1, scaling linearly (1017 MiB and 500 MiB at B = 8). That is 5.3% of one sequence's KV
(2.40 GB at 16K), so on its own it does not change the capacity picture; it matters only once the
time comparison is a tie.

## Caveats

- Zero-copy on PCIe is reported in `tables.md` as UNVALIDATED: no in-kernel host-read measurement
  exists on this box, and the modelled result (210 ms/token at 16K full offload) is worse than copy.
- The copy branch is `analyze.pipeline_step`, imported unchanged; it reproduces the 24 measured
  configurations with mean error 1.3% (16K) and 3.2% (8K), as before.
- `c_other` is defined as `T/L - c_attn`, so the step work outside the decoder layers (drafter,
  lm_head, sampling) stays in "other" for both branches and f = 0 reproduces T exactly.
