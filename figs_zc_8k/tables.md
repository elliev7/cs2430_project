## Table 2, extended with zero-copy

c_attn source: PLACEHOLDER: HBM roofline at 864 GB/s (lower bound; conservative for zero-copy). eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter).

| | PCIe measured (copy) | GH200 ratio, copy (model) | GH200 ratio, zero-copy eta=1 | GH200 ratio, zero-copy eta=0.75 | GH200 ratio, zero-copy eta=0.5 |
|---|---|---|---|---|---|
| Link bandwidth (GB/s) | 13.5 | 89.8 | 89.8 x 1 | 89.8 x 0.75 | 89.8 x 0.5 |
| KV per sequence (GB) | 1.18 | 1.18 | 1.18 | 1.18 | 1.18 |
| Fetch time per layer (ms) | 2.43 | 0.36 | 0.36 | 0.49 | 0.73 |
| Ordinary step T_N (ms) | 34.9 | same | same | same | same |
| Speculative step T_S (ms) | 62.9 | same | same | same | same |
| Tokens per step tau | 2.52 | same | same | same | same |
| Attention share of layer time, ordinary / speculative | 4% / 2% | 4% / 2% | 4% / 2% | 4% / 2% | 4% / 2% |
| Offload budget, ordinary | 0.03 | 0.99 | 0.15 | 0.11 | 0.07 |
| Offload budget, speculative | 0.58 | 0.99 | 0.99 | 0.99 | 0.71 |
| Speculative beats ordinary above | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| ms/token at full offload, ordinary | 89.0 | 35.2 | 46.6 | 51.0 | 59.8 |
| ms/token at full offload, speculative | 42.9 | 28.7 | 33.8 | 35.8 | 39.7 |
| Staging GPU memory, B=1 (MiB) | 62 | 62 | 0 | 0 | 0 |
| Staging GPU memory, B=8 (MiB) | 500 | 500 | 0 | 0 | 0 |

(Budget = largest offloaded fraction staying within 5% of ordinary decoding with nothing offloaded, 34.9 ms/token; 'none' = already above that with nothing offloaded. Staging memory = 2 slots x B sequences x one layer of KV at the mean context (7993 tokens).)

## Sensitivity: zero-copy at the GH200 ratio (eta x attention scale)

eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter). attn_scale multiplies c_attn (0.5 guards against an inflated attention path).

| attn_scale | eta | budget ordinary | budget speculative | spec beats ord above | full-offload ms/token ord | spec | vs copy GH200 ord | spec |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.15 | 0.99 | 0.00 | 46.6 | 33.8 | +11.4 | +5.1 |
| 1 | 0.75 | 0.11 | 0.99 | 0.00 | 51.0 | 35.8 | +15.8 | +7.1 |
| 1 | 0.5 | 0.07 | 0.71 | 0.00 | 59.8 | 39.7 | +24.5 | +11.1 |
| 0.5 | 1 | 0.14 | 0.99 | 0.00 | 47.3 | 34.1 | +12.1 | +5.5 |
| 0.5 | 0.75 | 0.10 | 0.99 | 0.00 | 51.7 | 36.1 | +16.5 | +7.4 |
| 0.5 | 0.5 | 0.07 | 0.69 | 0.00 | 60.4 | 40.0 | +25.2 | +11.4 |

## Zero-copy on PCIe (UNVALIDATED)

No in-kernel host-read measurement exists on PCIe; eta=1 assumed. Budget ordinary 0.02, speculative 0.21; full-offload 121.0 / 67.4 ms/token.

## Checks

- Copy branch vs measured: mean |error| 3.2%, max 7.6% over 12 configurations
- Copy budgets at GH200 ratio: ordinary 0.99, speculative 0.99; on PCIe (model): ordinary 0.09, speculative 0.78
- Layers with c_attn > T/L (clamped): 0
- Prompts: 6, mean context while decoding 7993 tokens
