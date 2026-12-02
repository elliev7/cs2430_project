# Loop summary: eviction key for upstream LLMServingSim

Goal: lower mean TTFT of policy `candidate` at 640 blocks, no host tier, seeds 1,2,3 x 600 requests.
Verify: `python3 examples/llmservingsim/policy_bench.py metric --policies candidate --seeds 1,2,3 --n 600`.
Guard: `.venv/bin/python -m pytest -q tests` (37 passed).

| | Metric (ms) |
|---|---|
| Baseline (LRU over free cached blocks) | 136.451 |
| Final (commit e2e3027) | 126.097 |
| Belady oracle, same seeds (corrected Nov 29: counts queued requests as pending uses; was 113.335) | 108.949 |

8 iterations plus one fork round: 4 kept (1, 2, 3, guided fork branch), 5 discarded (4, 5, 6, 7, 8).
Fork: random branch reached 127.194, guided branch 126.097; guided selected and cherry-picked.

Final key (lowest evicted first): (known shared, not private suffix, document request count,
deeper first, free-list position). See `k_candidate` in `examples/llmservingsim/policies.py`.

Held-out seeds 11-15: hit ratio 45.1% vs 36.6% default and 51.8% oracle at 640 blocks; ahead of every
re-implemented published rule at 640, 1024 and 1536 blocks on all five seeds; tied with document-LFU at
384 blocks (29.7% vs 29.3%, ahead on 4 of 5 seeds). Results in `results/llmservingsim/policies/`.

Not done: the rate sweep (2, 4, 8 req/s) suggested by the setup review; target/drafter KV managed separately.
