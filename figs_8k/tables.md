## Table 2 values (paste into the report)

| | PCIe (measured) | GH200 ratio |
|---|---|---|
| Effective link bandwidth B_link (GB/s) | 23.1 | 89.8 |
| KV per sequence nb (GB) | 1.18 | 1.18 |
| Ordinary step T_N (ms) | 34.9 | same |
| Speculative step T_S (ms) | 62.9 | same |
| Tokens per step tau | 2.52 | same |
| Hidden fraction eta | 0.12 | same |
| Offload budget, ordinary f_N | 0.08 | 0.33 |
| Offload budget, speculative f_S | 0.64 | 1.00 |

## Numbers for the text

- Speculative speedup over ordinary decoding (all on GPU): 1.22x (34.9 -> 28.5 ms/token)
- Raw pinned host->GPU bandwidth (linkbench, GPU busy): 13.4 GB/s; link-to-memory ratio 1/64 (GH200: 1/10)
- Effective bandwidth and eta: fit, from 59 slowed-down runs; copy efficiency 1.00 applied to the GH200-ratio link (89.8 -> 89.8 GB/s)
- Measured crossing of the baseline line: ordinary 0.00, speculative 0.46
- Model budget on PCIe: ordinary 0.08, speculative 0.64; projected at GH200 ratio: ordinary 0.33, speculative 1.00
- Speculative beats ordinary at the same offload fraction above f = 0.00 (measured), 0.00 (model, PCIe), 0.00 (projected, GH200 ratio)
- Link bandwidth taken at 16 MiB transfers (closest to one layer's K+V, 31 MiB)
- Offloaded runs matching all-GPU output token for token: 72/72
- Prompts: 6, mean context during decoding 7993 tokens

## Mean over prompts per configuration

|                               |   tpot_ms |   step_ms |   tau |   h2d_mb_per_step |   peak_gpu_gib |
|:------------------------------|----------:|----------:|------:|------------------:|---------------:|
| ('ordinary', 'hbm', 0.0)      |     34.87 |     34.87 |  1    |              0    |          19.09 |
| ('ordinary', 'ours', 0.0)     |     35.91 |     35.91 |  1    |              0    |          19.09 |
| ('ordinary', 'ours', 0.11)    |     39.26 |     39.26 |  1    |            129.68 |          20.81 |
| ('ordinary', 'ours', 0.25)    |     46.84 |     46.84 |  1    |            291.41 |          23.45 |
| ('ordinary', 'ours', 0.49)    |     60.18 |     60.18 |  1    |            582.52 |          25.52 |
| ('ordinary', 'ours', 0.74)    |     73.39 |     73.39 |  1    |            873.63 |          20.48 |
| ('ordinary', 'ours', 0.98)    |     88.79 |     88.79 |  1    |           1160.86 |          20.8  |
| ('ordinary', 'ours', 0.99)    |     89.49 |     89.49 |  1    |           1172.49 |          20.81 |
| ('speculative', 'hbm', 0.0)   |     28.5  |     62.91 |  2.52 |              0    |          21.13 |
| ('speculative', 'ours', 0.0)  |     28.55 |     63.02 |  2.52 |              0    |          21.13 |
| ('speculative', 'ours', 0.11) |     29.42 |     64.96 |  2.52 |            130.09 |          24.65 |
| ('speculative', 'ours', 0.25) |     31.54 |     69.68 |  2.52 |            291.79 |          26.77 |
| ('speculative', 'ours', 0.49) |     35.32 |     78.1  |  2.52 |            582.84 |          22.07 |
| ('speculative', 'ours', 0.74) |     39.11 |     86.53 |  2.52 |            873.89 |          22.81 |
| ('speculative', 'ours', 0.98) |     50.36 |     93.92 |  1.91 |           1150.63 |          22.83 |
| ('speculative', 'ours', 0.99) |     35.42 |     95.99 |  3.13 |           1179.25 |          22.92 |
