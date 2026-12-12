# Literature review: KV-cache eviction and cache-state management in LLM serving

Date: 2026-11-28. Scope: how serving systems decide what to keep, evict, offload or restore in the attention KV cache, as input to a simulation that implements victim-selection rules over a vLLM-style block pool (16-token blocks, chained prefix hashes, refcounts, optional host tier with a bandwidth-limited recall path, otherwise recompute), on a workload of many requests over long shared document prefixes with a block-drafter speculative-decoding model.

Reading depth legend used throughout:

- **[T]** policy text read in the paper body (formula or algorithm quoted from the paper).
- **[A]** abstract only.
- **[W]** web source outside pwc/arXiv (docs, conference page).
- **[S]** title seen in a search/citation listing only; not opened.
- A dagger (†) marks a venue or number recalled from memory and **not** confirmed by a tool in this session. arXiv IDs and titles without a dagger were confirmed by pwc or arXiv tools.

---

## 1. What was searched

Order followed: Papers with Code MCP (`pwc`) first, arXiv MCP second, WebSearch last. No personal or project identifiers were put in any query.

### 1.1 pwc (`mcp__pwc__*`)

| # | Tool / mode | Query or seed | What came back |
|---|---|---|---|
| 1 | search_papers, hybrid | "KV cache eviction policy LLM serving prefix cache" | 25 hits. Relevant: KVFlow 2507.07400, LMCache 2510.09665, KVShare 2503.16525, Cake 2410.03065, "Randomization Boosts KV Caching" 2601.18999, "Cache Engineering for Agents" 2610.28577. Most of the rest are intra-sequence token-eviction papers (NACL, CAKE 2503.12491, KeyDiff, KVzip, Lookahead Q-Cache, GraphKV, ReST-KV, DropKV, RestoreKV, CONF-KV, SmallKV, KVpop, NoHairCache, "Learning to Evict from Key-Value Cache" 2602.10238). |
| 2 | search_papers, semantic | "stateful LLM serving multi-turn conversation KV cache reuse across requests" | 20 hits, mostly cross-context/multi-agent KV reuse (CacheBlend, KVLink, KVCOMM, KV Packet, LRAgent, EpiCache), EVOKE (Zenodo, not arXiv). No new eviction policy. |
| 3 | search_papers, hybrid | "KV cache offloading tiered storage host memory SSD LLM inference" | LMCache, InstInfer 2409.04992, "When the KV Cache Is Slower Than the GPU" 2610.21500, OasisKV 2608.08097, InfiniGen 2406.19707, Harvest 2602.00328, "Comparative Characterization of KV Cache Management Strategies" 2604.05012, plus compression papers (KIVI, MiniCache, Scissorhands, XQuant). |
| 4 | search_papers, keyword | "RAGCache knowledge caching retrieval-augmented generation" | RAGCache 2404.12457 (only hit). |
| 5 | search_papers, hybrid | "workflow-aware KV cache management LLM agents eviction" | KVFlow, PBKV 2605.06472, "Cache Engineering for Agents", ForesightKV, a Task-Aware KV compression OpenReview entry, EVOKE. |
| 6 | search_papers, hybrid | "speculative decoding KV cache management memory serving" | xLLM report 2510.14686, RAPID 2502.20330, SpeCache 2503.16163 (speculative *caching*, not speculative decoding), compression papers. **Nothing combining prefix-cache eviction with speculative decoding.** |
| 7 | search_papers, hybrid | "Pensieve stateful LLM serving conversation history cache" | Pensieve 2312.05516. |
| 8 | search_papers, hybrid | "Cost-efficient LLM serving multi-turn conversations CachedAttention AttentionStore" | Not found in pwc (Pensieve returned instead). Exact-title keyword retry: 0 hits. |
| 9 | search_papers, hybrid | "MemServe context caching disaggregated LLM serving elastic memory pool" | MemServe 2406.17565, Infinite-LLM 2401.02669, PagedAttention 2309.06180. |
| 10 | search_papers, hybrid | "Marconi prefix caching hybrid LLMs" | Marconi 2411.19379. |
| 11 | search_papers, hybrid then keyword | "KV cache in the wild characterizing workload cloud provider eviction"; "KV cache workload characterization cloud provider" | Not found in pwc (hybrid returned unrelated token-eviction papers; keyword 0 hits). |
| 12 | search_papers, hybrid | "Continuum KV cache time-to-live tool call multi-turn agent scheduling" | Continuum 2511.02230, EpiCache, Tvcache 2602.10986. |
| 13 | search_papers, hybrid | "CacheGen KV cache compression streaming context loading" | CacheGen 2310.07240, DeltaKV, KVzip, TailorKV. |
| 14 | search_papers, hybrid then keyword | "HCache fast state restoration ..."; "HCache" | Hybrid: rate-limited. Keyword: not found (unrelated compression papers). |
| 15 | search_papers, hybrid then keyword | "IMPRESS importance-informed multi-tier prefix KV storage" | Hybrid: unrelated. Keyword: 0 hits. |
| 16 | search_papers, hybrid then keyword | "Pie pooling CPU memory ..."; exact title | Hybrid: unrelated (Splitwise, ALISA). Keyword: 0 hits. |
| 17 | search_papers, hybrid | "Mooncake KVCache-centric disaggregated architecture LLM serving" | Mooncake 2407.00079, KVServe 2605.13734, ShadowKV. |
| 18 | search_papers, hybrid then keyword | "CXL memory KV cache LLM inference"; "CXL KV cache" | Hybrid: rate-limited. Keyword: 0 hits. |
| 19 | search_papers, keyword | "AsymCache" | 0 hits. |
| 20 | search_papers, keyword | "block diffusion drafter speculative decoding parallel draft" | Block-drafter SD papers exist: "Accelerating Speculative Decoding with Block Diffusion Draft Trees" 2604.12989, D3D 2611.06425, BASTION 2605.29727, D-PACE 2605.18810, JetSpec 2606.18394. None is about cache management (titles only). |
| 21 | get_related_papers | 2404.12457 (RAGCache), limit 10 | Cache-Craft 2502.15734, TurboRAG 2410.07590, CAG 2412.15605, RAGBoost 2511.03475, TeleRAG, SubGCache, CoinRAG. All RAG chunk-cache reuse; none opened. |
| 22 | get_paper_lineage | 2411.19379 (Marconi); 2507.07400 (KVFlow) | Both empty (catalog has explicit links only; empty does not mean no successors). |
| 23 | get_related_papers | 2511.02230 (Continuum), limit 10 | ThunderAgent 2602.13692, TAO 2610.37230, TokenPilot 2606.17016, PBKV, "Ready Cohorts" 2608.12123, and others. |

pwc rate-limited twice on hybrid mode; the affected queries were re-run in keyword mode.

### 1.2 arXiv (`mcp__arxiv__*`)

| # | Tool | Query / ID | What came back |
|---|---|---|---|
| 1 | search_papers | `ti:"CachedAttention" OR ti:"AttentionStore"` | CachedAttention 2403.19708. |
| 2 | search_papers | `ti:"HCache" OR (ti:"state restoration" AND abs:"LLM")` | HCache 2410.05004, Krul 2507.08045, "Bounded-State Restoration" 2608.17826. |
| 3 | search_papers | `ti:"KV Cache" AND (ti:"in the Wild" OR ti:"Characterizing")` | "The Storage View Of KV Cache" 2611.10178, 2604.05012, "Characterizing ... SSD Offloading in LMCache" 2610.21249, robot-fleet thrashing 2611.01404. The "in the wild" paper itself was fetched directly by ID (2506.02634). |
| 4 | search_papers | `ti:"Pie" AND ti:"Pooling CPU Memory"` | Pie 2411.09317. |
| 5 | search_papers | `abs:"KV cache" AND (abs:"CXL" OR abs:"unified memory")` | 32 total; first 8: CXL-SpecKV 2512.11920, CXL PNM 2511.00321, "A CXL Memory Rack for Multi-Turn LLM Serving" 2607.18141, HybridGen 2604.18529, SAC 2606.19746, 2609.10790, DPS 2609.34380, Photonic-CXL 2607.27187. Titles only; none opened. |
| 6 | search_papers | `abs:"speculative decoding" AND abs:"KV cache" AND (eviction OR prefix caching OR memory management OR offload)` | 19 total; first 10 include **SpecStream 2609.33184**, **Dustin 2606.24957**, Nightjar 2512.22420, Spexis 2609.34370, SpecExtend 2505.20776, VeriCache 2605.17613, FlashOffloading 2611.07542, KV-management survey 2607.02574. |
| 7 | search_papers, sort by date, from 2025-06-01 | `(abs:"KV cache" OR abs:"prefix cache") AND abs:"eviction" AND (serving OR prefix) AND (LRU OR recompute OR recomputation)` | 40 total; first 25 read as titles. Key: PARK 2611.34584, LoomKV 2611.32954, "Recompute or Restore?" 2611.15126, Intent-Aware Caching 2611.09715, **Penelope 2611.00391**, HiState 2610.41508, WAKMan 2610.36355, KV Residency 2610.22863, KVTether 2609.39819, **RR-Evict 2609.32278**, **"When Fancy Eviction Fails" 2609.28870**, LRU mean-field 2609.02027, multi-tenant admission 2608.01657, CacheScout 2608.14624, Multi-Segment Attention 2606.02964. Results 26-40 were not paged. |
| 8 | search_papers | `ti:"IMPRESS" AND abs:"KV"` | 0 hits (IMPRESS is not on arXiv as far as this search shows). |
| 9 | search_papers, sort by date | `abs:"prefix cache" AND abs:"eviction" AND (head OR suffix OR tail OR "radix tree" OR leaf)` | 3 hits: RR-Evict, IntentKV 2606.09916, PEEK 2607.02525. |
| 10 | search_papers, sort by date | `abs:"speculative decoding" AND ("prefix caching" OR "cache eviction" OR "draft model KV" OR "KV offloading")` | 18 total; first 10 include **DFly2 2611.34776**, SPORK 2607.03333, LumoTree 2609.23900, "Exact on Paper" 2611.29663. None proposes an eviction rule. |
| 11 | search_papers | `ti:"AsymCache" OR ti:"InferCept" OR (position-dependent AND KV cache AND eviction)` | InferCept 2402.01869. AsymCache not found. |
| 12 | search_papers | titles: UniCache / Buoy / Lachesis / TripleKV / AsymCache / EfficientAgent / SARIA | Found TripleKV 2611.25112, EfficientAgent 2609.33762, SARIA 2610.31169, Lachesis 2610.08378. "UniCache" returned a different (multimodal compression) paper 2609.32831. Buoy, AsymCache, and the prefix-eviction UniCache not found. |
| 13 | search_papers | titles: "Unifying Prefix Cache Eviction" / "Cache Replacement for Prefix Caching" / ConServe / CacheSched | Only HiState returned; the four targets not found by title. |
| 14 | get_abstract | 2611.00391, 2609.32278, 2609.28870, 2610.41508, 2610.36355, 2610.22863, 2609.39819, 2608.14624, 2611.15126, 2611.34584, 2609.33184, 2606.24957, 2611.10178, 2410.03065, 2601.18999, 2605.06472, 2610.21500, 2506.02634, 2611.34776 | All returned (two needed a retry after timeouts). |
| 15 | download_paper + search_paper_text / offset reads | 2404.12457, 2411.19379, 2506.02634, 2507.07400, 2511.02230, 2312.05516, 2403.19708, 2609.28870, 2611.00391, 2609.32278, 2611.34584, 2510.09665, 2609.33184, 2406.17565, 2407.00079, 2410.05004, 2411.09317, 2402.01869 | Targeted passages only (eviction sections, formulas); no paper was read end to end. |
| 16 | citation_graph | 2312.05516 (Pensieve), max 60 | Succeeded: 60 of 124 citing papers returned. Only the title list was extracted from the saved result (not the full JSON). Surfaced: Penelope, RR-Evict, HiState, KV Residency, Storage View, TripleKV, SARIA, Lachesis, EfficientAgent, CXL Memory Rack, and title-only items (Buoy, UniCache prefix-eviction, ConServe, CacheSched, Contexture, FlexKV, Range, TempoKV, "When Cache Pressure Becomes a Trap", "Hot-Cold Tiering of HBM and High Bandwidth Flash", SwiftCache, a system-aware KV survey). |
| 17 | citation_graph | 2404.12457 (RAGCache); 2506.02634 (KVCache in the wild) | **Both rate-limited by Semantic Scholar (three attempts in total). No citation data for these two seeds.** |

### 1.3 Web (outside pwc/arXiv)

| # | Query | Result |
|---|---|---|
| 1 | vLLM automatic prefix caching design, free block queue | vLLM design doc "Automatic Prefix Caching" (docs.vllm.ai, v0.7.1 to v0.8.5). |
| 2 | SGLang RadixCache evict leaf LRU lock_ref, HiCache | SGLang paper 2312.07104, docs.sglang.io radix eviction policy page, third-party code walkthroughs. HiCache tier movement not resolved. |
| 3 | IMPRESS FAST 2025 | USENIX FAST '25 presentation page and author PDF. |
| 4 | LMCache eviction policy configuration | docs.lmcache.ai configuration reference; NVIDIA Dynamo and AWS pages (third-party). |
| 5 | AsymCache position-dependent recomputation cost KV cache eviction vLLM | Resolved: AsymCache is the system in arXiv 2606.02964, "Multi-Segment Attention: Enabling Efficient KV-Cache Management for Faster Large Language Model Serving" (the ID and title had already appeared in arXiv listing 7; the AsymCache name and the policy description come from web summaries, not from the paper text). |
| 6 | "Buoy" "Cache Replacement for Prefix Caching" | Buoy not found. Surfaced instead (web only, abstracts not read): SAECache arXiv 2605.18825 ("Not All Tokens Are Worth Caching", semantic-adaptive prefix-cache eviction, four queues with learned weights), "Tail-Optimized Caching for LLM Inference" arXiv 2510.15152, and a "Learned Prefix Caching" paper named only in a snippet. |
| 7 | "UniCache" "Unifying Prefix Cache Eviction for Heterogeneous LLM Serving Workloads" | Not found. Surfaced (web only): Jenga arXiv 2503.18292 (eviction must be aligned across heterogeneous layer types so a prefix stays hittable), TokenLake arXiv 2508.17219 (segment-level prefix cache pool). |
| 8 | papers citing "KVCache Cache in the Wild" / RAGCache (substitute for the rate-limited citation graphs) | USENIX ATC '25 page confirms the venue of 2506.02634; snippet gives its gains (3.9% more cache hits, up to 41.4% better mean response time vs LRU/LFU). One citing paper surfaced: CacheWise arXiv 2606.16824 (coding agents; prefix-aware scheduling plus reuse-aware eviction). No citing list for RAGCache was obtained. This is a weak substitute for a citation graph. |
| 9 | speculative decoding + draft model KV + prefix caching + eviction + acceptance rate | No paper on prefix-cache eviction that accounts for the drafter or acceptance. Adjacent (web only, not read): "Strong Drafts Need Compact Memories: Long-Context Speculative Decoding with Compressed KV Cache" arXiv 2608.30252, "Towards Green Text Generation: Memory-Based Speculative Decoding" arXiv 2611.16714, a study of SD in vLLM arXiv 2601.11580, SpecServe arXiv 2503.05096. |

Web queries 5 to 9 were added after the arXiv citation-graph tool was rate-limited, to cover the same ground by other means. Everything in rows 5 to 9 is marked [W] below.

### 1.4 Coverage limits

- Search listings were truncated (25 of 40, 8 of 32, 10 of 19, 10 of 18, 60 of 124).
- Two of three citation graphs failed.
- Paper bodies were sampled around eviction sections, not read in full; gains are quoted from abstracts unless marked [T].
- Venues were mostly not confirmed by tools (dagger).

---

## 2. Table of systems

Fields: (a) unit, (b) victim rule, (c) signals, (d) fate of evicted state, (e) reported gain and baseline.

### 2.1 Production engines

| System | ID / URL | (a) Unit | (b) Victim rule | (c) Signals | (d) Fate | (e) Gain / baseline |
|---|---|---|---|---|---|---|
| vLLM automatic prefix caching [W] (PagedAttention, arXiv 2309.06180, SOSP'23†) | docs.vllm.ai/en/v0.8.5/design/v1/prefix_caching.html | Fixed-size block; hash = own tokens + all preceding tokens | Blocks with ref_cnt = 0 sit in a doubly linked free queue; allocation pops the head (least recently freed). A request's blocks are appended in reverse order, so its **last blocks are evicted first**. A popped block's hash is removed from the map. | Recency of free, refcount, position within the request (via append order) | Dropped; recompute on next use | Baseline for most papers below |
| SGLang RadixAttention [W] (arXiv 2312.07104) | docs.sglang.io/docs/advanced_features/radix_eviction_policy | Radix-tree node (variable-length token span); only leaves evictable | Evict the least recently used **leaf** with lock_ref = 0; parent becomes evictable once it is a leaf. Docs list `lru` (default), `lfu`, `slru`, `tlru`, `priority`. | Recency, tree position (leaf), lock refcount | Dropped (HiCache adds host/disk tiers; mechanism not verified here) | Baseline for KVFlow, RR-Evict, Penelope |
| LMCache [T, W] | arXiv 2510.09665; docs.lmcache.ai | Token chunk (fixed chunk of tokens, hashed) per tier | `cache_policy` in {LRU (default), LFU, FIFO}; newer server mode evicts at a watermark (third-party page: trigger 0.8, ratio 0.2). The paper exposes locate/evict/pin/compress/move APIs for an external controller rather than a new policy. | Recency or frequency; per-tier capacity | Demoted GPU to CPU to disk/remote, or dropped | Paper reports throughput gains vs engine-only caching (not extracted) |
| Mooncake [T] | arXiv 2407.00079 (FAST'25†) | Paged block in a CPU-memory pool; hash chained with prefix for dedup | Not prescribed: "LRU, LFU, or algorithms based on request characteristics". Specialised eviction for partial hits is listed as future work. | n/a | Stays in DRAM/SSD pool, moved by RDMA | Gains are from KV-centric scheduling, not eviction |
| MemServe [T] | arXiv 2406.17565 (title on arXiv v3: "MemServe: Flexible Mem Pool for Building Disaggregated LLM Serving with Caching") | MemPool index entries | Index API has `evict`; no policy formula found. Global prompt tree copes with stale entries via a TTL of minutes. | n/a | n/a | Not extracted |

### 2.2 Multi-turn / stateful

| System | ID | (a) Unit | (b) Victim rule | (c) Signals | (d) Fate | (e) Gain / baseline |
|---|---|---|---|---|---|---|
| Pensieve [T] | arXiv 2312.05516 (EuroSys'25, DOI 10.1145/3689031.3696086) | Chunk of 32 tokens within a conversation | Evict ascending retention value **V = Cost(s, l) / T**, where Cost(s, l) = Cost_attn(s, l) + Cost_other(s) is the profiled recompute cost of a chunk of size s with context length l, and T is time since the conversation was last active. Leading chunks are cheaper, so eviction proceeds **from the front** of a conversation. Dropped tokens are recomputed together with the new prompt. | Recency (per conversation), position/context length, recompute cost | GPU to CPU, then dropped | Not extracted this session |
| CachedAttention / AttentionStore [T] | arXiv 2403.19708 (USENIX ATC'24†) | **Whole conversation session** ("either all used or none") | Scheduler-aware: look-ahead window over the job queue of length (C_mem + C_disk) / S_kv; sessions inside the window are exempt; for memory-to-disk the session at the window tail goes first. Prefetch from disk for queued jobs. | Known future use from the queue, tier capacities | Host memory to disk to dropped | Not extracted this session |
| InferCept [T] | arXiv 2402.01869 (ICML'24) | Paused request's whole context | Per interception choose preserve / discard / swap by **minimum GPU memory waste**, using three waste equations (memory x time held or recomputed); swap is pipelined and chunked. | Predicted interception time, context size, recompute and swap cost | Kept, dropped, or swapped to CPU | 1.6-2x throughput vs vLLM (abstract) |
| Continuum [T] | arXiv 2511.02230 | Program (agent session) KV | Pin after a tool-call turn for a TTL tau chosen by comparing Cost(tau, r) = MemUsage(r)/M x tau against Benefit(r) = CacheMissCost(r) + OutOfOrderCost(r), with CacheMissCost(r) = MemUsage(r) x PrefillReload(r) / M, weighted by the probability P(tau, f) that tool f returns within tau; free on expiry. | Per-tool latency history, memory footprint, prefill/reload cost, queueing delay | Dropped on TTL expiry (or reloaded) | Abstract: improves average job completion time on SWE-Bench/BFCL/OpenHands (figure not extracted) |
| LRU mean-field model [S] | arXiv 2609.02027 | Conversation | Analysis of LRU hit ratio | n/a | n/a | Title only |

### 2.3 Cost-, frequency- and compute-aware

| System | ID | (a) Unit | (b) Victim rule | (c) Signals | (d) Fate | (e) Gain / baseline |
|---|---|---|---|---|---|---|
| RAGCache (PGDSF) [T] | arXiv 2404.12457 | Knowledge-tree node = one retrieved document's KV given its prefix path | **Priority = Clock + Frequency x Cost / Size**, lowest evicted. Clock = max priority of the last evicted set (one clock per tier). Cost/Size = (1/m) sum_i Cost_i / NewSize_i over the m requests that missed the node, Cost_i from bilinear interpolation of profiled prefill time over (cached, non-cached) lengths. Tree placement keeps prefixes in the faster tier (as I read the truncated passage). | Frequency in a window, recency (clock), size in tokens, prefix-dependent recompute cost | GPU to host memory to freed | Hit rate 1.02-1.32x vs GDSF, 1.06-1.62x vs LRU, 1.06-1.75x vs LFU; TTFT 1.05-1.29x lower |
| Marconi [T] | arXiv 2411.19379 (MLSys'25†) | Radix node (KV + SSM state) for hybrid models | **S(n) = recency(n) + alpha x flop_efficiency(n)**, both normalised to (0,1); flop_efficiency = FLOPs saved across layers / bytes of all states; children's savings relative to parent; alpha tuned retrospectively from a snapshot (alpha = 0 is LRU). | Recency, compute saved per byte | Dropped | Token hit rate +19.0-219.7% vs LRU; P95 TTFT down up to 71.1% |
| "When Fancy Eviction Fails" [T] | arXiv 2609.28870 | Block in HBM; session in the large pool | 14 policies on >20B-token production traces: LRU is robust; gap to Belady remains. Offline oracle **BeladyCompute: evict max ComputeIntensity(i) x TimeUntilNextAccess(i)**. Online **RandomCompute: sample blocks, evict min ComputeIntensity(i) / TimeSinceLastAccess(i)**. Sampling fragments prefixes (9.21 holes per request on average), fixed by **partial-node eviction** of contiguous chunks. Also quick demotion (S3-FIFO) for one-hit prompts. | Recency, depth-dependent FLOPs, one-hit detection, capacity regime | Dropped (HBM) / pool | RandomCompute: 0.638 compute-savings ratio at 24 GiB, +10.4 points vs LRU; compute-awareness matters on 1 of 6 traces (gap <= 1.1 points on the others) |
| PARK [T, partial] | arXiv 2611.34584 | Idle session prefix on an endpoint | Priority-bucket retention index: Gittins-style **expected reuse value per byte-epoch**, favouring intermediate-length prefixes; coupled with shadow-price routing. Exact index formula (their Section 5.3) not extracted. | Continuation probability, prefill tokens saved, bytes, time | Dropped (vLLM-local) | Single replica vs native LRU: prior-prefix token loss 13.26% to 2.17%, throughput +36.7% |
| AsymCache [W for the policy; ID confirmed on arXiv] | arXiv 2606.02964 ("Multi-Segment Attention ...") | vLLM block | Per web summaries: LFU extended with a per-block, position-aware recomputation-cost term, so among equally frequent blocks the cheaper one is evicted first; a global coefficient is adapted from a sliding window of reuse intervals. Multi-Segment Attention lets the kernel reuse non-contiguous cached segments. Formula not read. | Frequency, position-dependent recompute cost, reuse intervals | Dropped | Up to 2.03x lower TTFT vs vLLM (web snippet, unverified) |
| SAECache [W] | arXiv 2605.18825 | Prefix block | Semantic-adaptive eviction with four block-type queues and learned weighting (snippet only) | Block semantic type | Dropped | 1.4-2.7x TTFT (snippet, unverified) |
| KVRouting [A] | arXiv 2601.18999 | Cached prefix per worker | Randomised (competitive) eviction combined with learned routing | Recency plus randomisation | Dropped | Up to 6.92x hit rate, 14.06x TTFT vs prior methods (abstract) |

### 2.4 Workload- and trace-driven

| System | ID | (a) Unit | (b) Victim rule | (c) Signals | (d) Fate | (e) Gain / baseline |
|---|---|---|---|---|---|---|
| "KVCache Cache in the Wild" [T] | arXiv 2506.02634 (USENIX ATC'25 per acknowledgments) | vLLM block | **Priority = (ReuseProb_w(t, life), -Offset)**, lexicographic, lowest evicted. ReuseProb_w: exponential fit to recently sampled reuse-time data for the request's workload category w, evaluated at time since last access and capped by expected lifespan. Offset = prefix length of the block, so **head blocks rank higher**. Frequency deliberately dropped. Reference implementation: vLLM PR 22236. | Request category, time since last access, block offset, lifespan | Dropped | 3.9% more cache hits and up to 41.4% better mean response time vs LRU/LFU [W, snippet of the abstract] |
| CacheWise [W] | arXiv 2606.16824 | KV per coding-agent session | Prefix-aware request scheduling plus reuse-aware eviction (snippet only; rule not read) | Reuse estimates | n/a | Not extracted |
| WAKMan [A] | arXiv 2610.36355 | vLLM block/prefix | Chooses between recency-oriented (LRU) and frequency-oriented (S3-FIFO) policies from live traffic | Online hit statistics | Dropped | +5 points hit rate vs LRU on average over 20 mixes |
| "Storage View of KV Cache" [A] | arXiv 2611.10178 | Block (characterisation over 11 traces) | Advocates three generic signals: workload id, session id, session completion | Those three | Tier placement | Up to 22% more within-session hits, up to 40% less dead state |
| "KV Residency" [A] | arXiv 2610.22863 | Session | LRU vs clairvoyant furthest-next-use vs **multi-resolution retention** (demote the LRU session's KV to int4 instead of dropping) | Recency | Quantised in place | At 1/10 of peak demand: recompute share 63% (LRU), 31% (clairvoyant), 13.6% (MRR) |
| EfficientAgent [A] | arXiv 2609.33762 | Host-tier entries | Size the host tier to the "reuse working set" via a stack-distance model; when too small, stop writing large refills of evicted context | Stack distance, tier size | Host DRAM | 93% fewer recomputed tokens when sized correctly; offload pays when the GPU has little compute per byte of host bandwidth |

### 2.5 Agent- and workflow-aware

| System | ID | (a) Unit | (b) Victim rule | (c) Signals | (d) Fate | (e) Gain / baseline |
|---|---|---|---|---|---|---|
| KVFlow [T] | arXiv 2507.07400 (NeurIPS'25†) | SGLang radix node | Each agent gets steps-to-execution from an Agent Step Graph (AND join: max(...) + 1; OR join: min(...) + 1). Assign to the last node of the agent's fixed prompt, propagate up; a shared node takes the **minimum over children**. Varying suffixes get the highest eviction priority. Evict suffixes first, then nodes by descending steps-to-execution. Prefetch CPU to GPU for next-step agents. | Workflow graph, tree position | GPU to CPU, prefetched back | Not extracted (PBKV reports up to 1.26x over KVFlow) |
| PBKV [A] | arXiv 2605.06472 | Cache entry per agent context | Predict next agent invocations, estimate reuse potential, keep high-potential entries; conservative use of predictions | Learned workflow prediction | GPU to host with prefetch | Up to 1.85x vs LRU; up to 1.26x vs KVFlow |
| CacheScout [A] | arXiv 2608.14624 | Agent fixed context | Online-learned agent transition model guides eviction and prefetch | Transition statistics | Evict / prefetch | +10-18 points hit rate, TTFT down 18-45% vs vLLM |
| KVTether [A] | arXiv 2609.39819 | Message-level KV with lifecycle state | Reclaim dead KV first, then preserve live-but-idle KV over newer entries | Harness lifecycle events | Reclaimed | Latency down up to 26.3% vs LMCache |
| RR-Evict [T] | arXiv 2609.32278 | Tail chunk of an agent trajectory | Group evictable leaves by agent, visit agents **round-robin**, reclaim one tail chunk each. Analytical model: retained fraction h = (m - na)/ns per idle agent. No prediction. | Trajectory identity, tree position (tail) | Dropped | P99 TTFT down up to 75.4% vs LRU |
| Penelope [T] | arXiv 2611.00391 | Block within a private history | LRU chooses the history; then **head-first**: trace back from the LRU leaf, skip the prefix shared across sessions, release the earliest private segment. Missing segments are tracked and recomputed via a phantom request while the retained suffix is reused. One eviction order across GPU and CPU tiers. | Recency, sharing boundary, position | GPU to CPU to dropped, unified | Mean TTFT down up to 60% (GPU only) and 76% (two-tier) vs SGLang; vs block-level tail eviction: TTFT 12-29% lower at similar hit rate |
| TripleKV [A] | arXiv 2611.25112 | Block across GPU/DRAM/SSD | Tool-latency predictor drives SSD to DRAM prefetch; DRAM as victim cache of GPU | Predicted tool completion | Three tiers | P95 TTFT down up to 49% vs tiered vLLM |
| HiState [A] | arXiv 2610.41508 | KV entries and recurrent checkpoints (hybrid models) | Checkpoints to SSD, KV in fast memory; adaptive checkpoint interval; unified eviction | Hit accesses all KV but one checkpoint | SSD / memory | Up to 5.73x P99 TTFT vs vLLM-Marconi |
| Lachesis, SARIA [A] | arXiv 2610.08378, 2610.31169 | Lifetime group; block | Placement by known lifetime (HBM vs flash); selective SSD persistence by reuse history | Lifetime, eviction/reuse history | Flash / SSD | See abstracts |

### 2.6 Tiered storage, offload and restore

| System | ID | (a) Unit | (b) Rule | (c) Signals | (d) Fate | (e) Gain / baseline |
|---|---|---|---|---|---|---|
| CacheGen [A, pwc] | arXiv 2310.07240 (SIGCOMM'24†) | Context chunk bitstream | No eviction policy; adaptive compression level per chunk vs falling back to text | Network bandwidth | Compressed, streamed | Not extracted |
| HCache [T] | arXiv 2410.05004 (EuroSys'25†) | Per-layer hidden states | Restore from stored hidden states instead of KV; in the evaluation KV is evicted at the end of every round. No victim rule. | I/O vs compute balance | Hidden states on SSD | TTFT 1.27-1.90x vs KV offload, 2.21-3.57x vs recompute |
| Cake [A] | arXiv 2410.03065 | Token chunk | Not eviction: on a hit, **compute from the front while loading from the back** until they meet | Storage bandwidth, GPU load | n/a | 2.6x TTFT vs compute-only or load-only |
| Pie [T] | arXiv 2411.09317 | Layer of KV | Performance-transparent swapping through a FIFO over layers; adaptive expansion. Measures GH200 CPU-GPU bandwidth. | Layer order, swap latency | Swapped to CPU | Not extracted |
| IMPRESS [W] | usenix.org/conference/fast25/presentation/chen-weijian-impress (no arXiv ID found) | Prefix KV chunks on disk | Load only important tokens' KV; reorder chunks by importance density; score-based cache management (details not read) | Token importance, similarity across heads | Disk | TTFT down up to 2.8x |
| "When the KV Cache Is Slower Than the GPU" [A] | arXiv 2610.21500 | Remote-tier hit | Cost model: a hit pays only if tier bandwidth exceeds **B\* = s x R** (bytes per token x recompute rate; 2.53 GB/s there) and the prompt exceeds about 17k tokens because of a fixed per-hit cost T0 of about 0.33 s | Bandwidth, recompute rate, fixed cost | Remote | p99 83.32 s to 0.67 s after fixes |
| "Recompute or Restore?" [A] | arXiv 2611.15126 | Prefix on an NPU stack | Host-DRAM tier with a scheduler-aware event model; benefit depends on transfer sharing the engine thread | Transfer and scheduling cost | Host DRAM | SLO attainment 22.8% to 100% in overload |
| CXL / flash tiers [S] | 2607.18141, 2606.19746, 2511.00321, 2512.11920 and others | n/a | Not opened | n/a | CXL / flash | Titles only |

### 2.7 Intra-sequence token eviction and speculative decoding

| System | ID | Note |
|---|---|---|
| Token-importance eviction family [S, pwc] | Scissorhands 2305.17118, NACL 2408.03675, Ada-KV 2407.11550, CAKE 2503.12491, KeyDiff 2504.15364, KVzip 2505.23416, InfiniGen 2406.19707 | Unit is a token (per layer/head); score is attention-based importance; evicted tokens are lost (InfiniGen keeps them on CPU). These are lossy and change outputs, so they break exact prefix-hash reuse unless the hash covers the selection. Not opened individually. |
| SpecStream [T, partial] | arXiv 2609.33184 | SD with CPU offload: **offloads only Target-committed history**, keeps candidate (unverified) state on GPU, streams KV chunks shared by all queries in a verification round, drafts during transfer bubbles. Per-token cost model T_SD(q) = (T_D + T_V + T_R) / E[U(q)]. The word "evict" does not occur in the text: no victim rule. 1.41x / 1.32x vs an offloading baseline. |
| Dustin [A] | arXiv 2606.24957 | SD where verification is bottlenecked by KV loading; sparse verification using draft lookahead plus target attention to pick tokens. Intra-sequence, lossy. |
| DFly2 [A] | arXiv 2611.34776 | Block-parallel drafter that reads the target's KV and index selection, so it keeps no cache of its own; states that a drafter's own cache "costs prefill time, prefix-cache hits and decode concurrency". Removes the drafter cache rather than managing it. |
| Nightjar [A, snippet] | arXiv 2512.22420 | Adapts SD on/off with load; not cache eviction. |
| "Strong Drafts Need Compact Memories" [W] | arXiv 2608.30252 | Long-context SD with a compressed KV cache for the drafter (title and snippet only). Compression of drafter memory, not pool eviction. |
| "Memory-Based Speculative Decoding" [W] | arXiv 2611.16714 | Snippet: the usual acceptance break-even formula stops predicting outcomes once KV caching is in place. Not read. |
| Jenga [W] | arXiv 2503.18292 | Heterogeneous layer types: a prefix hit needs the prefix present in every layer type's cache, so eviction must be aligned across them. Structurally the same coupling as target plus drafter KV; not read. |

---

## 3. Taxonomy

1. **Unit of eviction.** Token (compression family) < fixed block (vLLM, Pensieve chunks, KVCache-in-the-wild, Penelope) < radix node (SGLang, Marconi, KVFlow, RAGCache document node) < tail chunk per trajectory (RR-Evict) < whole session (CachedAttention, Continuum, PARK, KV Residency) < layer (Pie) or alternative representation (HCache hidden states, int4 demotion, hybrid checkpoints). 2609.28870 argues the right unit depends on capacity: block-level in HBM, session-level in a large pool.
2. **Signal used.**
   - Recency only: vLLM, SGLang, LMCache defaults.
   - Recency x recompute cost: Pensieve (Cost/T), RandomCompute (ComputeIntensity/idle), Marconi (recency + alpha x FLOP/byte).
   - Frequency x cost / size: RAGCache PGDSF.
   - Fitted reuse probability: KVCache-in-the-wild; PARK (value per byte-epoch).
   - Known or predicted future use: CachedAttention (queue), KVFlow (graph), PBKV, CacheScout, TripleKV, Continuum (tool latency), KVTether and Lachesis (lifecycle).
   - Fairness across sessions: RR-Evict.
   - Policy selection: WAKMan.
3. **Which end of a chain.** Tail-first by construction (vLLM free-queue order, SGLang leaf-first, RR-Evict). Head-first with gap support (Pensieve, Penelope). Anywhere, then repaired by partial-node eviction (RandomCompute). Head protected (KVCache-in-the-wild's -Offset, KVFlow's min-over-children, RAGCache's tree placement).
4. **Fate of evicted state.** Drop and recompute; demote to host/SSD/remote (LMCache, Mooncake, CachedAttention, Penelope, TripleKV); change representation (CacheGen, HCache, int4, IMPRESS subset).
5. **Restore-path decision.** Separate from victim choice in almost every system: Cake (compute and load concurrently), 2610.21500 (B\* break-even), InferCept (min-waste among preserve/discard/swap), Continuum (TTL from reload cost), EfficientAgent (when offload pays).

---

## 4. Gap analysis

Every statement of the form "not found" below means not found in the searches listed in Section 1, which were truncated and partly rate-limited. Absence from this search does not establish absence from the literature. This area produced many preprints in the last three months, several of which were seen only as titles.

### (i) Using the recompute-versus-recall cost asymmetry in victim selection

What exists:

- The *restore-time* trade-off is well studied: Cake, HCache, 2610.21500 (hit pays only if bandwidth > s x R, plus a fixed cost that makes short prefixes not worth recalling), EfficientAgent, 2611.15126, InferCept, Continuum's TTL.
- Position-dependent *recompute* cost is used in victim scores by Pensieve, RandomCompute, Marconi, Penelope, and (per web summaries) AsymCache.
- Penelope and RAGCache keep one priority order across GPU and CPU tiers.

What I did not find:

- A victim score in which the cost of losing a block is **min(recompute cost at its depth, recall cost at the current link bandwidth)**, so that the ranking changes with host bandwidth. Recompute cost grows with depth while recall cost per block is flat, so there is a crossover depth: shallow blocks are cheaper to recompute than to recall, deep blocks the reverse. The existing scores use recompute cost only, which implicitly assumes no tier or an equally slow one.
- A per-block **demote-or-drop** decision tied to that crossover (do not spend host bytes or link time on blocks below the crossover depth). EfficientAgent's "stop writing large refills" and SARIA's selective persistence are the nearest, and work at coarser granularity on other signals.
- Treatment of the fast-link regime (unified or tightly coupled host memory), where recall is cheap enough that GPU residency matters mostly for blocks in active use. Pie measures such a link but manages layers, not prefix-cache victims.

### (ii) Speculative-decoding awareness

What exists: SpecStream (offload only target-committed KV; streamed restore shared across a verification round), Dustin (sparse verification), DFly2 (drafter shares the target cache), Nightjar (load-adaptive SD), and, from web search only, a compressed drafter cache (2608.30252). Jenga (2503.18292, web only) handles a structurally similar coupling for heterogeneous layer types.

What I did not find:

- Any **prefix-cache victim rule** that accounts for the drafter's KV as a second, smaller, cheaper-to-rebuild cache over the same prefixes, or that couples the two (a target hit without the drafter state loses the SD speedup or forces a drafter prefill).
- Any eviction or admission rule that uses **acceptance rate or verifier width**: speculative tail blocks have a survival probability, and SD shortens decode time, which shortens the interval during which blocks are pinned and changes the reuse-time distribution that policies such as KVCache-in-the-wild fit.
- Any evaluation of the policies in Section 2 under SD at all; every eviction paper read here evaluates plain autoregressive decoding.

### (iii) Choosing which part of a shared chain to evict under chained hashing

What exists, and it narrows this gap considerably:

- Penelope: head-first eviction of the *private* history after the shared prefix, with missing-segment tracking and suffix reuse (SGLang).
- Pensieve: front-first within a conversation, recomputing dropped tokens with the new prompt.
- 2609.28870: block-level compute-aware eviction, the fragmentation it causes, and partial-node eviction as the fix; it notes that separating cache residency from prefix matching is what makes hole-tolerant reuse possible.
- RR-Evict: tail chunks, spread across trajectories.
- KVCache-in-the-wild: head blocks ranked higher. KVFlow: shared nodes inherit the most urgent child.

What I did not find:

- A policy for the **strict chained-hash regime with no gap support**, where evicting block k makes blocks k+1.. unreachable. There the true cost of a victim is the loss of its whole reachable subtree, and the true space freed is the subtree too. The engines handle this by only ever offering tails (vLLM order, SGLang leaves); none of the papers read prices an interior or head cut explicitly as "truncate at k".
- Head/interior eviction of the **shared** part of a chain. Penelope explicitly stops at the sharing boundary. For a workload dominated by long shared document prefixes, the shared part is most of the bytes, so this is the case that matters, and the interesting question is the optimal truncation depth per document given its fan-out.
- The interaction with a recall tier: a head or interior block that is demoted rather than dropped stays reachable (lookup can continue through the host tier), so "demote anywhere, drop only at the tail" is a legal middle ground. Penelope's unified GPU-CPU order is the closest; I did not see it framed as a reachability rule.

### Other observations relevant to the simulation

- Several papers report that plain LRU is hard to beat on hit ratio and that the wins come from weighting by compute saved (2609.28870), from tail latency (RR-Evict), or from knowing the future (KVFlow, CachedAttention). The simulation should therefore report compute-savings ratio and tail TTFT, not only block hit ratio.
- 2609.28870 gives a cheap diagnostic: run Belady and BeladyCompute on a trace sample; if their compute-savings gap is small, compute-aware policies will not help on that workload.
- For shared-document workloads, frequency carries real information (documents are re-requested), unlike the chat/agent traces where KVCache-in-the-wild and 2609.28870 found frequency unhelpful. PGDSF-style scores may do better here than those papers suggest.

---

## 5. Candidate policies for the simulation

Notation, per block b:

- d(b): depth in tokens of the block's end (block index x 16).
- T(b): time since last access. f(b): hit count in a sliding window. s: bytes per block.
- ref(b): refcount; only ref = 0 blocks are candidates.
- desc(b): cached blocks reachable only through b (its subtree in the hash chain, b included).
- fan(b): number of distinct live chains (requests/documents/sessions) passing through b.
- c_rec(d) = c_fixed + c_attn x d: time to recompute one block whose context length is d (Pensieve's Cost(s, l); Penelope's c_fixed/c_attn split). Profiled per model.
- c_rcl = t0/n + s/BW: time to recall one block from the host tier at bandwidth BW, with fixed per-recall cost t0 amortised over the n blocks of a batch (2610.21500).
- lambda(b): estimated reuse rate, either f(b)/window or a fitted exp(-T(b)/theta_w) for workload class w.

Baselines to keep: **B0** vLLM free-queue LRU (tail-first order), **B1** SGLang leaf-LRU, **B2** RR-Evict (round-robin tail chunks across documents), and the offline oracles Belady and BeladyCompute (score = c_rec(d) x time-until-next-access, evict max).

### P1. Cost-over-idle (Pensieve / RandomCompute)

    V1(b) = c_rec(d(b)) / T(b)          evict argmin

Two variants: **P1-tail** restricts candidates to chain tails (legal under strict chained hashing); **P1-hole** samples any ref = 0 block and frees its unreachable descendants with it. Derives from Pensieve (2312.05516) and RandomCompute (2609.28870). The comparison of the two variants measures how much of the published gain survives when holes are not allowed.

### P2. Prefix-aware GreedyDual-Size-Frequency at block level (RAGCache)

    H(b) = L + f(b) x c_rec(d(b)) / s        evict argmin over leaf blocks; then L := H(victim)

L is the GreedyDual clock (inflation value), one per tier if the host tier is enabled. f(b) on a shared head block is the sum over all chains through it, so shared heads are protected by frequency instead of by a hard rule. Derives from PGDSF (2404.12457). Targets the observation that frequency is informative for shared-document workloads.

### P3. Workload-aware reuse probability with head priority (KVCache in the wild)

    V3(b) = ( exp(-T(b)/theta_w) x 1[T(b) < life_w] ,  -d(b) )      lexicographic, evict argmin

theta_w and life_w fitted online per document class from sampled reuse intervals. A scalar variant for comparison with P1/P2: V3'(b) = exp(-T(b)/theta_w) x c_rec(d(b)). Derives from 2506.02634 and PARK's value-per-byte-epoch idea (2611.34584).

### P4. Chain-aware truncation (targets gap iii)

Treat an eviction as a cut: evicting b removes desc(b). Choose the cut with the least expected loss per byte actually freed:

    Loss(b)  = sum over x in desc(b) of  lambda(x) x c_rec(d(x))
    Freed(b) = s x |desc(b)|
    V4(b)    = Loss(b) / Freed(b)            evict argmin, free all of desc(b)

V4(b) is the mean of lambda x c_rec over the subtree. For a single unshared chain lambda is constant and c_rec rises with depth, so that mean is highest at the tail and falls as the cut moves towards the head: on value density alone V4 would truncate a cold chain at its head rather than nibble its tail, which is the opposite of the engine default and the same direction as Pensieve and Penelope, but paying for it by freeing the whole chain. Add a "free only what is needed" constraint (smallest subtree with Freed >= demand) to get the tail-nibbling variant, and compare the two. For shared chains, lambda(x) falls sharply past the point where chains diverge, so V4 cuts just after the divergence point of a cold branch and leaves the shared head: a priced version of KVFlow's "suffixes first". Maintain Loss and Freed incrementally as subtree sums. No paper found prices interior cuts this way; nearest are KVFlow's min-over-children propagation and Marconi's parent-relative savings.

### P5. Tier-asymmetric demote-or-drop (targets gap i)

With a host tier, the cost of losing GPU residency is the cheaper of recompute and recall:

    c_miss(b) = min( c_rec(d(b)) , c_rcl )                 if demotion is chosen
    d*        = (c_rcl - c_fixed) / c_attn                 crossover depth
    action(b) = DEMOTE if d(b) > d* and host has room, else DROP
    V5(b)     = lambda(b) x c_miss(b) / s                  evict argmin

Legality rule under chained hashing: a DEMOTE victim may be anywhere in a chain (it stays reachable through the host tier); a DROP victim must be a tail, or is evicted with desc(b) as in P4. As BW rises, d* falls and deep blocks become the cheapest victims (they are cheap to recall), so the policy moves from head-first (Pensieve, Penelope) towards tail-first demotion; as BW falls it converges to P1. Add host-link contention by inflating c_rcl with the current recall queue (2610.21500 shows synchronous recall can destabilise the queue). Derives from B\* = s x R (2610.21500), Cake (2410.03065), Penelope's unified order (2611.00391), EfficientAgent (2609.33762).

### P6. Speculative-decoding-aware joint pool (targets gap ii)

Two block classes per prefix: target blocks (bytes s_T, cost c_rec^T) and drafter blocks (s_D, c_rec^D), in one pool. With per-token acceptance alpha, verification width w, and relative drafter step cost kappa (one block-drafter pass relative to one target pass), the standard SD speedup is

    S(alpha, w) = (1 - alpha^(w+1)) / ((1 - alpha) x (1 + kappa))

Score a class-m block of prefix p as recompute value plus the decode-time value it enables:

    V6(b, m) = lambda(b) x [ c_rec^m(d(b)) + 1[m = D] x q(p) x L_out x t_T x (1 - 1/S) ] / s_m     evict argmin

q(p) is the probability that the next request on p decodes with SD and finds the target KV present (the drafter state is only useful jointly), L_out the expected output length, t_T the target per-token decode time. Two additional rules:

- Never demote or hash blocks containing unverified draft tokens (SpecStream offloads only target-committed history); with 16-token blocks the trailing partial block is unhashed anyway.
- Pin time shrinks by 1/S under SD, so refit theta_w (P3) and lambda with SD enabled rather than reusing autoregressive fits.

A degenerate comparison point is DFly2's design, in which the drafter has no KV of its own (s_D = 0), removing the coupling. The S formula is the standard speculative-decoding expectation adapted to a single-pass block drafter; the scoring rule is my construction, not taken from a paper. Nearest prior work: SpecStream (2609.33184), DFly2 (2611.34776).

### Suggested evaluation matrix

Capacity (tight HBM vs ample) x host tier (off, slow link, fast link) x SD (off, on) x metrics (block hit ratio, compute-savings ratio as in 2609.28870, mean and P99 TTFT, holes per request, host-link utilisation). Run Belady and BeladyCompute first as the diagnostic for whether cost-aware scores can help on the document workload.

---

## 6. Sources I could not verify

- **AsymCache**: now located as arXiv 2606.02964 (ID and title confirmed on arXiv; the name-to-paper mapping and the policy description rest on web summaries only, and its formula was not read).
- **Buoy** ("Efficient and Effective Cache Replacement for Prefix Caching") and **UniCache** ("Unifying Prefix Cache Eviction for Heterogeneous LLM Serving Workloads"): not found on pwc, arXiv, or the web; known only as titles in a Semantic Scholar citing list. Both look directly relevant.
- **SAECache 2605.18825, CacheWise 2606.16824, Tail-Optimized Caching 2510.15152, Jenga 2503.18292, TokenLake 2508.17219, 2608.30252, 2611.16714, 2601.11580, SpecServe 2503.05096**: surfaced by web search only; IDs come from result URLs, contents not read.
- **ConServe**, **CacheSched**, **Contexture**, **FlexKV**, **Range**, **TempoKV**, **SwiftCache**, "When Cache Pressure Becomes a Trap", "Hot-Cold Tiering of HBM and High Bandwidth Flash": titles seen only in the Semantic Scholar citing list for Pensieve; not located on arXiv by title, not opened. Buoy and UniCache look directly relevant.
- **IMPRESS**: exists (USENIX FAST '25 page, web only); no arXiv ID found; its cache-management score was not read.
- **SGLang HiCache**: how evicted nodes move to host/disk tiers was not confirmed from an official source.
- **MORI** (a baseline named in the KVTether abstract): not searched.
- **Citing papers of RAGCache and of KVCache-in-the-wild**: citation graph rate-limited; a web search substituted and found one citing paper (CacheWise). Coverage of their follow-ups is therefore poor.
- **CXL / unified-memory papers** (2607.18141, 2606.19746, 2511.00321, 2512.11920, 2609.10790, 2609.34380, 2607.27187) and the token-importance family: confirmed to exist, contents not read.
- **Venues marked with a dagger** and any gain marked "not extracted" were not confirmed in this session.
- PARK's exact retention-index formula and Continuum's final TTL-selection rule were read only partially.
