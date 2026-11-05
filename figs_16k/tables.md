## Table 2 values (paste into the report)

| | PCIe (measured) | GH200 ratio |
|---|---|---|
| Effective link bandwidth B_link (GB/s) | 17.6 | 89.8 |
| KV per sequence nb (GB) | 2.40 | 2.40 |
| Ordinary step T_N (ms) | 34.6 | same |
| Speculative step T_S (ms) | 91.6 | same |
| Tokens per step tau | 1.90 | same |
| Hidden fraction eta | 0.25 | same |
| Offload budget, ordinary f_N | 0.06 | 0.33 |
| Offload budget, speculative f_S | none (slower even with nothing offloaded) | none (slower even with nothing offloaded) |

## Numbers for the text

- Speculative speedup over ordinary decoding (all on GPU): 0.71x (34.6 -> 49.1 ms/token)
- Raw pinned host->GPU bandwidth (linkbench, GPU busy): 13.5 GB/s; link-to-memory ratio 1/64 (GH200: 1/10)
- Effective bandwidth and eta: fit, from 60 slowed-down runs; copy efficiency 1.00 applied to the GH200-ratio link (89.8 -> 89.8 GB/s)
- Measured crossing of the baseline line: ordinary 0.00, speculative 0.00
- Model budget on PCIe: ordinary 0.06, speculative none (slower even with nothing offloaded); projected at GH200 ratio: ordinary 0.33, speculative none (slower even with nothing offloaded)
- Speculative beats ordinary at the same offload fraction above f = 0.20 (measured), 0.16 (model, PCIe), 0.83 (projected, GH200 ratio)
- Link bandwidth taken at 64 MiB transfers (closest to one layer's K+V, 64 MiB)
- Offloaded runs matching all-GPU output token for token: 72/72
- Prompts: 6, mean context during decoding 16268 tokens

## Mean over prompts per configuration

|                               |   tpot_ms |   step_ms |   tau |   h2d_mb_per_step |   peak_gpu_gib |
|:------------------------------|----------:|----------:|------:|------------------:|---------------:|
| ('ordinary', 'hbm', 0.0)      |     34.64 |     34.64 |   1   |              0    |          21.05 |
| ('ordinary', 'ours', 0.0)     |     34.7  |     34.7  |   1   |              0    |          21.05 |
| ('ordinary', 'ours', 0.11)    |     43.15 |     43.15 |   1   |            265.47 |          24.86 |
| ('ordinary', 'ours', 0.25)    |     63.32 |     63.32 |   1   |            596.66 |          29.63 |
| ('ordinary', 'ours', 0.5)     |     99.5  |     99.5  |   1   |           1192.8  |          32.16 |
| ('ordinary', 'ours', 0.74)    |    135.67 |    135.67 |   1   |           1788.94 |          24.29 |
| ('ordinary', 'ours', 0.99)    |    179.33 |    179.33 |   1   |           2385.08 |          24.94 |
| ('speculative', 'hbm', 0.0)   |     49.06 |     91.56 |   1.9 |              0    |          25.24 |
| ('speculative', 'ours', 0.0)  |     49.08 |     91.61 |   1.9 |              0    |          25.24 |
| ('speculative', 'ours', 0.11) |     51.95 |     96.96 |   1.9 |            265.89 |          30.15 |
| ('speculative', 'ours', 0.25) |     59.11 |    110.31 |   1.9 |            597    |          35.16 |
| ('speculative', 'ours', 0.5)  |     72    |    134.35 |   1.9 |           1193.02 |          31.05 |
| ('speculative', 'ours', 0.74) |     84.88 |    158.36 |   1.9 |           1789.03 |          29.2  |
| ('speculative', 'ours', 0.99) |     97.77 |    182.41 |   1.9 |           2385.04 |          29.16 |
