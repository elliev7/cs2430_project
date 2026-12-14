| Context | Drafter | τ (tokens/step) | Step (ms) | Time per token (ms) | Same output as no drafter |
| --- | --- | --- | --- | --- | --- |
| 8K | No drafter | 1.00 ± 0.00 | 30.7 | 30.7 ± 0.0 | 6/6 |
| 8K | EAGLE-3 chain, 4 tokens | 1.82 ± 0.19 | 37.2 | 21.9 ± 3.1 | 3/6 |
| 8K | EAGLE-3 tree, 16 tokens | 2.20 ± 0.27 | 39.1 | 19.9 ± 3.8 | 2/6 |
| 8K | EAGLE-3 tree, 32 tokens | 2.45 ± 0.36 | 47.1 | 22.5 ± 4.9 | 2/6 |
| 16K | No drafter | 1.00 ± 0.00 | 32.6 | 32.6 ± 0.0 | 6/6 |
| 16K | EAGLE-3 chain, 4 tokens | 2.02 ± 0.07 | 39.5 | 19.6 ± 0.7 | 3/6 |
| 16K | EAGLE-3 tree, 16 tokens | 2.48 ± 0.14 | 41.4 | 17.0 ± 1.0 | 3/6 |
| 16K | EAGLE-3 tree, 32 tokens | 2.77 ± 0.19 | 51.2 | 18.9 ± 1.3 | 2/6 |

Mean over prompts ± standard error, whole KV cache on the GPU.
