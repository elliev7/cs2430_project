## Table 2 values (paste into the report)

| | PCIe (measured) | GH200 ratio (model) |
|---|---|---|
| Link bandwidth (GB/s) | 13.5 | 89.8 |
| KV per sequence (GB) | 2.40 | 2.40 |
| Fetch time per layer (ms) | 4.95 | 0.74 |
| Ordinary step T_N (ms) | 34.6 | same |
| Speculative step T_S (ms) | 91.6 | same |
| Tokens per step tau | 1.90 | same |
| Offload budget, ordinary | 0.02 | 0.99 |
| Offload budget, speculative | none | none |
| Speculative beats ordinary above | 0.20 | never |

(Budget = largest offloaded fraction staying within 5% of ordinary decoding with nothing offloaded, 34.6 ms/token; 'none' = already above that with nothing offloaded. Crossover 'never' = speculative stays slower.)

## Numbers for the text

- All on GPU: ordinary 34.6 ms/token, speculative 49.1 ms/token -> speculative is 0.71x the speed of ordinary
- Link-to-memory ratio: 13.5/864 = 1/64 (GH200: 1/10)
- Per-layer fetch 4.95 ms on PCIe vs per-layer compute 0.96 ms (ordinary) / 2.54 ms (speculative); at GH200 ratio the fetch is 0.74 ms
- Model validation (no fitted parameters): mean |error| 1.3%, max 4.2% over 12 measured configurations
- Budgets on PCIe: measured ordinary 0.02, speculative none; model ordinary 0.07, speculative none
- Budgets at GH200 ratio (model): ordinary 0.99, speculative none
- Speculative beats ordinary at the same offloaded fraction above: measured 0.20, model PCIe 0.20, model GH200 ratio never
- Offloaded runs matching all-GPU output token for token: 72/72
- Prompts: 6, mean context while decoding 16268 tokens

## Mean over prompts per configuration (R = layers kept on the GPU)

|                             |   offload_fraction |   tpot_ms |   step_ms |   tau |   h2d_mb_per_step |
|:----------------------------|-------------------:|----------:|----------:|------:|------------------:|
| ('ordinary', 'hbm', 36)     |               0    |     34.64 |     34.64 |   1   |              0    |
| ('ordinary', 'ours', 36)    |               0    |     34.7  |     34.7  |   1   |              0    |
| ('ordinary', 'ours', 32)    |               0.11 |     43.15 |     43.15 |   1   |            265.47 |
| ('ordinary', 'ours', 27)    |               0.25 |     63.32 |     63.32 |   1   |            596.66 |
| ('ordinary', 'ours', 18)    |               0.5  |     99.5  |     99.5  |   1   |           1192.8  |
| ('ordinary', 'ours', 9)     |               0.74 |    135.67 |    135.67 |   1   |           1788.94 |
| ('ordinary', 'ours', 0)     |               0.99 |    179.33 |    179.33 |   1   |           2385.08 |
| ('speculative', 'hbm', 36)  |               0    |     49.06 |     91.56 |   1.9 |              0    |
| ('speculative', 'ours', 36) |               0    |     49.08 |     91.61 |   1.9 |              0    |
| ('speculative', 'ours', 32) |               0.11 |     51.95 |     96.96 |   1.9 |            265.89 |
| ('speculative', 'ours', 27) |               0.25 |     59.11 |    110.31 |   1.9 |            597    |
| ('speculative', 'ours', 18) |               0.5  |     72    |    134.35 |   1.9 |           1193.02 |
| ('speculative', 'ours', 9)  |               0.74 |     84.88 |    158.36 |   1.9 |           1789.03 |
| ('speculative', 'ours', 0)  |               0.99 |     97.77 |    182.41 |   1.9 |           2385.04 |
