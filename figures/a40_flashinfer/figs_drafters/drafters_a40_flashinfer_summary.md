| Context | Drafter | τ (tokens/step) | Step (ms) | Time per token (ms) | Same output as no drafter |
| --- | --- | --- | --- | --- | --- |
| 8K | No drafter | 1.00 ± 0.00 | 30.7 | 30.7 ± 0.0 | 24/24 |
| 8K | EAGLE-3 chain, 4 tokens | 1.90 ± 0.07 | 37.4 | 20.5 ± 1.0 | 8/24 |
| 8K | EAGLE-3 tree, 16 tokens | 2.36 ± 0.09 | 39.1 | 17.4 ± 1.0 | 9/24 |
| 8K | EAGLE-3 tree, 32 tokens | 2.73 ± 0.13 | 47.2 | 18.8 ± 1.4 | 6/24 |
| 8K | DFlash | 2.51 ± 0.19 | 39.9 | 17.8 ± 1.2 | 11/24 |
| 16K | No drafter | 1.00 ± 0.00 | 33.0 | 33.0 ± 0.2 | 24/24 |
| 16K | EAGLE-3 chain, 4 tokens | 1.81 ± 0.08 | 39.7 | 23.1 ± 1.3 | 10/24 |
| 16K | EAGLE-3 tree, 16 tokens | 2.19 ± 0.12 | 41.7 | 20.9 ± 1.6 | 11/24 |
| 16K | EAGLE-3 tree, 32 tokens | 2.50 ± 0.16 | 51.7 | 23.4 ± 2.1 | 6/24 |
| 16K | DFlash | 2.02 ± 0.16 | 42.9 | 23.9 ± 1.6 | 8/24 |

Mean over prompts ± standard error, whole KV cache on the GPU.
