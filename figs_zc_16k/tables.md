## Table 2, extended with zero-copy

c_attn source: measured (layer_times_16k.jsonl). eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter).

| | PCIe measured (copy) | GH200 ratio, copy (model) | GH200 ratio, zero-copy eta=1 | GH200 ratio, zero-copy eta=0.75 | GH200 ratio, zero-copy eta=0.5 |
|---|---|---|---|---|---|
| Link bandwidth (GB/s) | 13.5 | 89.8 | 89.8 x 1 | 89.8 x 0.75 | 89.8 x 0.5 |
| KV per sequence (GB) | 2.40 | 2.40 | 2.40 | 2.40 | 2.40 |
| Fetch time per layer (ms) | 4.95 | 0.74 | 0.74 | 0.99 | 1.48 |
| Ordinary step T_N (ms) | 34.6 | same | same | same | same |
| Speculative step T_S (ms) | 91.6 | same | same | same | same |
| Tokens per step tau | 1.90 | same | same | same | same |
| Attention share of layer time, ordinary / speculative | 43% / 60% | 43% / 60% | 43% / 60% | 43% / 60% | 43% / 60% |
| Offload budget, ordinary | 0.02 | 0.99 | 0.15 | 0.08 | 0.04 |
| Offload budget, speculative | none | none | none | none | none |
| Speculative beats ordinary above | 0.20 | never | never | 0.69 | 0.37 |
| ms/token at full offload, ordinary | 179.3 | 35.4 | 46.4 | 55.3 | 73.1 |
| ms/token at full offload, speculative | 97.8 | 49.5 | 49.1 | 49.1 | 49.1 |
| Staging GPU memory, B=1 (MiB) | 127 | 127 | 0 | 0 | 0 |
| Staging GPU memory, B=8 (MiB) | 1017 | 1017 | 0 | 0 | 0 |

(Budget = largest offloaded fraction staying within 5% of ordinary decoding with nothing offloaded, 34.6 ms/token; 'none' = already above that with nothing offloaded. Staging memory = 2 slots x B sequences x one layer of KV at the mean context (16268 tokens).)

## Sensitivity: zero-copy at the GH200 ratio (eta x attention scale)

eta = ASSUMED fraction of link bandwidth achieved by in-kernel host loads (the only assumed parameter). attn_scale multiplies c_attn (0.5 guards against an inflated attention path).

| attn_scale | eta | budget ordinary | budget speculative | spec beats ord above | full-offload ms/token ord | spec | vs copy GH200 ord | spec |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.15 | none | never | 46.4 | 49.1 | +11.1 | -0.4 |
| 1 | 0.75 | 0.08 | none | 0.69 | 55.3 | 49.1 | +19.9 | -0.4 |
| 1 | 0.5 | 0.04 | none | 0.37 | 73.1 | 49.1 | +37.7 | -0.4 |
| 0.5 | 1 | 0.09 | none | 0.74 | 53.8 | 49.1 | +18.5 | -0.4 |
| 0.5 | 0.75 | 0.06 | none | 0.60 | 62.8 | 53.3 | +27.4 | +3.9 |
| 0.5 | 0.5 | 0.04 | none | 0.45 | 80.6 | 62.9 | +45.2 | +13.4 |

## Zero-copy on PCIe (UNVALIDATED)

No in-kernel host-read measurement exists on PCIe; eta=1 assumed. Budget ordinary 0.01, speculative none; full-offload 197.8 / 114.9 ms/token.

## Checks

- Copy branch vs measured: mean |error| 1.3%, max 4.2% over 12 configurations
- Copy budgets at GH200 ratio: ordinary 0.99, speculative none; on PCIe (model): ordinary 0.07, speculative none
- (mode, prompt, layer) samples with c_attn > T/L, clamped to T/L: 2 of 432
- Prompts: 6, mean context while decoding 16268 tokens
