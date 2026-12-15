| Context | Drafter | τ (tokens/step) | Step (ms) | Time per token (ms) | Same output as no drafter |
| --- | --- | --- | --- | --- | --- |
| 8K | No drafter | 1.00 ± 0.00 | 30.7 | 30.7 ± 0.0 | 24/24 |
| 8K | EAGLE-3 chain, 4 tokens | 1.90 ± 0.07 | 37.3 | 20.4 ± 1.0 | 8/24 |
| 8K | EAGLE-3 tree, 16 tokens | 2.36 ± 0.09 | 39.0 | 17.3 ± 1.0 | 9/24 |
| 8K | EAGLE-3 tree, 32 tokens | 2.45 ± 0.36 | 47.1 | 22.5 ± 4.9 | 2/6 |
| 16K | No drafter | 1.00 ± 0.00 | 33.0 | 33.0 ± 0.2 | 24/24 |
| 16K | EAGLE-3 chain, 4 tokens | 1.81 ± 0.08 | 39.5 | 23.0 ± 1.3 | 10/24 |
| 16K | EAGLE-3 tree, 16 tokens | 2.19 ± 0.12 | 41.6 | 20.8 ± 1.6 | 11/24 |
| 16K | EAGLE-3 tree, 32 tokens | 2.77 ± 0.19 | 51.2 | 18.9 ± 1.3 | 2/6 |

Mean over prompts ± standard error, whole KV cache on the GPU.
