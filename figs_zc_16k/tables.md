## Table 2, extended with zero-copy

c_attn source: PLACEHOLDER: HBM roofline at 864 GB/s (lower bound; conservative for zero-copy). eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter).

| | PCIe measured (copy) | GH200 ratio, copy (model) | GH200 ratio, zero-copy eta=1 | GH200 ratio, zero-copy eta=0.75 | GH200 ratio, zero-copy eta=0.5 |
|---|---|---|---|---|---|
| Link bandwidth (GB/s) | 13.5 | 89.8 | 89.8 x 1 | 89.8 x 0.75 | 89.8 x 0.5 |
| KV per sequence (GB) | 2.40 | 2.40 | 2.40 | 2.40 | 2.40 |
| Fetch time per layer (ms) | 4.95 | 0.74 | 0.74 | 0.99 | 1.48 |
| Ordinary step T_N (ms) | 34.6 | same | same | same | same |
| Speculative step T_S (ms) | 91.6 | same | same | same | same |
| Tokens per step tau | 1.90 | same | same | same | same |
| Attention share of layer time, ordinary / speculative | 8% / 3% | 8% / 3% | 8% / 3% | 8% / 3% | 8% / 3% |
| Offload budget, ordinary | 0.02 | 0.99 | 0.07 | 0.05 | 0.03 |
| Offload budget, speculative | none | none | none | none | none |
| Speculative beats ordinary above | 0.20 | never | never | 0.94 | 0.61 |
| ms/token at full offload, ordinary | 179.3 | 35.4 | 58.6 | 67.5 | 85.3 |
| ms/token at full offload, speculative | 97.8 | 49.5 | 61.9 | 66.7 | 76.2 |
| Staging GPU memory, B=1 (MiB) | 127 | 127 | 0 | 0 | 0 |
| Staging GPU memory, B=8 (MiB) | 1017 | 1017 | 0 | 0 | 0 |

(Budget = largest offloaded fraction staying within 5% of ordinary decoding with nothing offloaded, 34.6 ms/token; 'none' = already above that with nothing offloaded. Staging memory = 2 slots x B sequences x one layer of KV at the mean context (16268 tokens).)

## Sensitivity: zero-copy at the GH200 ratio (eta x attention scale)

eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter). attn_scale multiplies c_attn (0.5 guards against an inflated attention path).

| attn_scale | eta | budget ordinary | budget speculative | spec beats ord above | full-offload ms/token ord | spec | vs copy GH200 ord | spec |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.07 | none | never | 58.6 | 61.9 | +23.2 | +12.4 |
| 1 | 0.75 | 0.05 | none | 0.94 | 67.5 | 66.7 | +32.1 | +17.2 |
| 1 | 0.5 | 0.03 | none | 0.61 | 85.3 | 76.2 | +49.9 | +26.8 |
| 0.5 | 1 | 0.07 | none | never | 60.0 | 62.6 | +24.6 | +13.2 |
| 0.5 | 0.75 | 0.05 | none | 0.90 | 68.9 | 67.4 | +33.5 | +18.0 |
| 0.5 | 0.5 | 0.03 | none | 0.59 | 86.7 | 77.0 | +51.3 | +27.5 |

## Zero-copy on PCIe (UNVALIDATED)

No in-kernel host-read measurement exists on PCIe; eta=1 assumed. Budget ordinary 0.01, speculative none; full-offload 210.0 / 143.1 ms/token.

## Checks

- Copy branch vs measured: mean |error| 1.3%, max 4.2% over 12 configurations
- Copy budgets at GH200 ratio: ordinary 0.99, speculative none; on PCIe (model): ordinary 0.07, speculative none
- Layers with c_attn > T/L (clamped): 0
- Prompts: 6, mean context while decoding 16268 tokens
