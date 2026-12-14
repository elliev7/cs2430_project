| Context | Drafter | τ (tokens/step) | Step (ms) | Time per token (ms) | Same output as no drafter |
| --- | --- | --- | --- | --- | --- |
| 8K | No drafter | 1.00 ± 0.00 | 30.8 | 30.8 ± 0.0 | 6/6 |
| 8K | EAGLE-3 chain, 4 tokens | 1.80 ± 0.18 | 36.4 | 21.7 ± 3.0 | 2/6 |
| 8K | DFlash | 2.43 ± 0.28 | 45.9 | 20.3 ± 2.4 | 1/6 |
| 16K | No drafter | 1.00 ± 0.00 | 33.2 | 33.2 ± 0.0 | 6/6 |
| 16K | EAGLE-3 chain, 4 tokens | 1.95 ± 0.05 | 39.2 | 20.2 ± 0.5 | 2/6 |
| 16K | DFlash | 1.90 ± 0.12 | 51.4 | 27.6 ± 1.5 | 3/6 |

Mean over prompts ± standard error, whole KV cache on the GPU.
