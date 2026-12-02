"""GPU-tier eviction policies for upstream LLMServingSim, installed at run time.

    cat policies.py probe.py | KVPOL_POLICY=slru KVPOL_OUT=x.json python - <serving args>

A policy is a key function (state, meta, free_index) -> sortable key. Among blocks
no request holds, empty blocks are taken first and cached blocks lowest key first.
"""
import atexit
import dataclasses
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

BLOCK_TOKENS = 16
HOST_BLOCK_TOKENS = 256
RECOMPUTE_SLOPE_TOKENS = 2048
COLD_GAP_FACTOR = 4
STAT_KEYS = ("evicted_cached", "evicted_reused", "orphaned", "allocations", "requests",
             "prompt_tokens", "gpu_hit_tokens", "host_hit_tokens", "readmissions",
             "readmit_recomputed_tokens")


@dataclass
class Meta:
    block_hash: int
    depth: int
    root: int
    parent: Optional[int]
    coarse_key: Optional[int]
    hits: int = 0
    priority: float = 0.0


@dataclass
class Doc:
    freq: int = 0
    last: Optional[int] = None
    gap: Optional[float] = None
    shared_depth: int = -1


@dataclass
class State:
    now: int = 0
    clock: float = 0.0
    mean_gap: Optional[float] = None
    meta: dict = field(default_factory=dict)
    docs: dict = field(default_factory=dict)
    seen: set = field(default_factory=set)
    pending: dict = field(default_factory=dict)
    counting_touches: bool = True
    host_has: Callable[[int], bool] = lambda key: False
    stats: dict = field(default_factory=lambda: dict.fromkeys(STAT_KEYS, 0))

    def doc(self, meta):
        return self.docs.get(meta.root) or Doc()

    def idle(self, meta):
        return max(self.now - (self.doc(meta).last or 0), 1)

    def host_backed(self, meta):
        return meta.coarse_key is not None and self.host_has(meta.coarse_key)

    def is_private(self, meta):
        doc = self.doc(meta)
        return doc.freq >= 2 and 0 <= doc.shared_depth < meta.depth

    def next_use(self, meta):
        times = self.pending.get(meta.block_hash)
        return times[0] if times else math.inf

    def consume_use(self, block_hashes, arrival):
        for block_hash in block_hashes:
            times = self.pending.get(block_hash)
            if times is None:
                continue
            if arrival not in times:
                raise RuntimeError(f"request arriving at {arrival} is not in the oracle's trace")
            times.remove(arrival)

    def refresh_priority(self, meta):
        meta.priority = self.clock + max(self.doc(meta).freq, 1)

    def record_eviction(self, meta):
        self.stats["evicted_cached"] += 1
        self.stats["evicted_reused"] += meta.hits > 0
        self.meta.pop(meta.block_hash, None)

    def record_arrival(self, root):
        """Returns a callable that undoes the update, for an admission that then fails."""
        doc = self.docs.setdefault(root, Doc())
        before = (dataclasses.replace(doc), self.mean_gap)
        if doc.last is not None:
            gap = self.now - doc.last
            doc.gap = gap if doc.gap is None else 0.5 * doc.gap + 0.5 * gap
        if self.stats["requests"]:
            self.mean_gap = self.now / self.stats["requests"]
        doc.freq += 1
        doc.last = self.now

        def undo():
            self.docs[root], self.mean_gap = before

        return undo


def recompute_cost(meta):
    return 1.0 + meta.depth * BLOCK_TOKENS / RECOMPUTE_SLOPE_TOKENS


def k_lfu(st, m, idx):
    return (st.doc(m).freq, -m.depth, idx)


def k_slru(st, m, idx):
    return (m.hits > 0, idx)


def k_gdsf(st, m, idx):
    return (m.priority, -m.depth, idx)


def k_host_first(st, m, idx):
    return (not st.is_private(m), not st.host_backed(m), idx)


def k_cost_idle(st, m, idx):
    return (1.0 / st.idle(m), -m.depth, idx)


def k_cost_idle_hole(st, m, idx):
    return (recompute_cost(m) / st.idle(m), idx)


def k_reuse_prob(st, m, idx):
    doc = st.doc(m)
    theta = doc.gap or (st.mean_gap or 1) * COLD_GAP_FACTOR
    return (round(math.exp(-st.idle(m) / theta), 3), -m.depth, idx)


def k_oracle(st, m, idx):
    return (-st.next_use(m), -m.depth, idx)


def k_candidate(st, m, idx):
    doc = st.doc(m)
    private = st.is_private(m)
    known = m.hits > 0 or (doc.freq >= 2 and not private)
    return (known, not private, doc.freq if known else 0, -m.depth if known else 0, idx)


@dataclass(frozen=True)
class Policy:
    key: Callable
    reclaims_orphans: bool = False
    ages_clock: bool = False


UPSTREAM = "upstream"
POLICIES = {
    "lfu": Policy(k_lfu),
    "slru": Policy(k_slru),
    "gdsf": Policy(k_gdsf, ages_clock=True),
    "host_first": Policy(k_host_first),
    "cost_idle": Policy(k_cost_idle),
    "cost_idle_hole": Policy(k_cost_idle_hole, reclaims_orphans=True),
    "reuse_prob": Policy(k_reuse_prob),
    "oracle": Policy(k_oracle),
    "candidate": Policy(k_candidate),
}


def reachable(st, index, block_hash, memo):
    """Whether a lookup walking the chain from its root can still arrive at `block_hash`."""
    path = []
    while block_hash is not None and block_hash not in memo:
        meta = st.meta.get(block_hash)
        if meta is None or block_hash not in index:
            memo[block_hash] = False
            break
        path.append(block_hash)
        block_hash = meta.parent
    result = True if block_hash is None else memo[block_hash]
    for visited in path:
        memo[visited] = result
    return result


def select_victims(st, policy, free, index, count):
    """Pick `count` of the `free` blocks; `index` maps block hash -> the block cached under it.

    Order: blocks with no live index entry, then (hole policies only) cached blocks whose
    chain is cut above them, then cached blocks by ascending policy key.
    """
    empty, orphans, cached, memo = [], [], [], {}
    for idx, block in enumerate(free):
        meta = st.meta.get(block.block_hash)
        if meta is None or index.get(block.block_hash) is not block:
            empty.append(block)
        elif policy.reclaims_orphans and not reachable(st, index, block.block_hash, memo):
            orphans.append((block, meta))
        else:
            cached.append((policy.key(st, meta, idx), block, meta))
    chosen = empty[:count]
    for block, meta in orphans[:count - len(chosen)]:
        st.stats["orphaned"] += 1
        del st.meta[meta.block_hash]
        chosen.append(block)
    if len(chosen) < count:
        cached.sort(key=lambda entry: entry[0])
        for _, block, meta in cached[:count - len(chosen)]:
            st.record_eviction(meta)
            if policy.ages_clock:
                st.clock = max(st.clock, meta.priority)
            chosen.append(block)
    return chosen


def count_free_list_evictions(st, free, index, count):
    for block in free[:count]:
        meta = st.meta.get(block.block_hash)
        if meta is not None and index.get(block.block_hash) is block:
            st.record_eviction(meta)


def chain_hashes(tokens, none_hash, block_tokens=BLOCK_TOKENS):
    hashes, parent = [], none_hash
    for start in range(0, len(tokens) - block_tokens + 1, block_tokens):
        parent = hash((parent, tuple(tokens[start:start + block_tokens])))
        hashes.append(parent)
    return hashes


def pending_uses(rows, none_hash):
    """block hash -> sorted arrival times of the requests that have not been admitted yet."""
    pending = {}
    for row in rows:
        for block_hash in chain_hashes(row["input_tok_ids"], none_hash):
            pending.setdefault(block_hash, []).append(row["arrival_time_ns"])
    for times in pending.values():
        times.sort()
    return pending


def install(st, policy, block_pool, kv_cache_manager, scheduler):
    """Wrap upstream's pool, manager and scheduler; `policy` None keeps upstream's victim order."""
    Pool = block_pool.BlockPool
    Manager = kv_cache_manager.TieredKVCacheManager
    Scheduler = scheduler.Scheduler
    originals = [(Pool, "cache_full_blocks"), (Pool, "touch"), (Pool, "get_new_blocks"),
                 (Manager, "__init__"), (Manager, "allocate_slots"), (Scheduler, "schedule")]
    originals = [(cls, name, getattr(cls, name)) for cls, name in originals]
    pool_cache, pool_touch, pool_get, mgr_init, mgr_allocate, sched_schedule = (
        original for _, _, original in originals)
    coarse = HOST_BLOCK_TOKENS // BLOCK_TOKENS

    def is_gpu(pool):
        return pool.tier == block_pool.Device.NPU

    def cache_full_blocks(self, block_hashes, blocks, num_cached_blocks, num_full_blocks):
        pool_cache(self, block_hashes, blocks, num_cached_blocks, num_full_blocks)
        if not (is_gpu(self) and self.enable_caching):
            return
        for i in range(num_cached_blocks, num_full_blocks):
            block_hash = blocks[i].block_hash
            if block_hash is None or block_hash in st.meta:
                continue
            coarse_end = coarse * (i // coarse) + coarse - 1
            meta = Meta(block_hash=block_hash, depth=i, root=block_hashes[0],
                        parent=block_hashes[i - 1] if i else None,
                        coarse_key=block_hashes[coarse_end] if coarse_end < len(block_hashes) else None)
            st.meta[block_hash] = meta
            st.refresh_priority(meta)

    def touch(self, blocks):
        pool_touch(self, blocks)
        if not is_gpu(self):
            return
        for block in blocks:
            meta = st.meta.get(block.block_hash)
            if meta is None or not st.counting_touches:
                continue
            meta.hits += 1
            doc = st.docs.get(meta.root)
            if doc is not None:
                doc.shared_depth = max(doc.shared_depth, meta.depth)
            st.refresh_priority(meta)

    def get_new_blocks(self, num_blocks):
        if not is_gpu(self) or num_blocks > self.get_num_free_blocks():
            return pool_get(self, num_blocks)
        free = self.free_block_queue.get_all_free_blocks()
        index = self.cached_block_hash_to_block
        st.stats["allocations"] += num_blocks
        if policy is None:
            count_free_list_evictions(st, free, index, num_blocks)
            return pool_get(self, num_blocks)
        chosen = select_victims(st, policy, free, index, num_blocks)
        for block in chosen:
            self.free_block_queue.remove(block)
            if self.enable_caching:
                self._maybe_evict_cached_block(block)
            if block.ref_cnt != 0:
                raise RuntimeError(f"policy chose pinned block {block.block_id}")
            block.ref_cnt += 1
        return chosen

    def manager_init(self, *args, **kwargs):
        mgr_init(self, *args, **kwargs)
        if self.block_size != BLOCK_TOKENS:
            raise RuntimeError(f"policies assume {BLOCK_TOKENS}-token blocks, got {self.block_size}")
        host_pools = self.lower_pools
        st.host_has = lambda key: bool(host_pools) and host_pools[0].get_cached_block(key) is not None

    def allocate_slots(self, req, num_new_tokens, new_computed_blocks=None,
                       num_new_computed_tokens=0, num_lower_tier_tokens=0):
        admitting = req.id not in self.num_cached_block
        first = req.id not in st.seen
        hashes = kv_cache_manager.request_block_hashes(req, self.block_size)
        undo_arrival = None
        if admitting and first and hashes:
            undo_arrival = st.record_arrival(hashes[0])
        st.counting_touches = first
        try:
            result = mgr_allocate(self, req, num_new_tokens, new_computed_blocks,
                                  num_new_computed_tokens, num_lower_tier_tokens)
        finally:
            st.counting_touches = True
        if result is None and undo_arrival:
            undo_arrival()
        if result is None or not admitting:
            return result
        if first:
            st.seen.add(req.id)
            st.consume_use(hashes, req.arrival)
            st.stats["requests"] += 1
            st.stats["prompt_tokens"] += req.num_tokens_reached
            st.stats["gpu_hit_tokens"] += num_new_computed_tokens
            st.stats["host_hit_tokens"] += num_lower_tier_tokens
        else:
            st.stats["readmissions"] += 1
            st.stats["readmit_recomputed_tokens"] += max(
                0, req.num_tokens_reached - num_new_computed_tokens - num_lower_tier_tokens)
        return result

    def schedule(self, current, *args, **kwargs):
        st.now = current
        return sched_schedule(self, current, *args, **kwargs)

    Pool.cache_full_blocks = cache_full_blocks
    Pool.touch = touch
    Pool.get_new_blocks = get_new_blocks
    Manager.__init__ = manager_init
    Manager.allocate_slots = allocate_slots
    Scheduler.schedule = schedule
    return originals


def uninstall(originals):
    for cls, name, original in originals:
        setattr(cls, name, original)


def install_from_env():
    name = os.environ.get("KVPOL_POLICY", UPSTREAM)
    if name != UPSTREAM and name not in POLICIES:
        raise SystemExit(f"unknown KVPOL_POLICY {name}; have {sorted(POLICIES)}")
    sys.path.insert(0, os.getcwd())
    from serving.core import block_pool, kv_cache_manager, scheduler

    st = State()
    if name == "oracle":
        with open(sys.argv[sys.argv.index("--dataset") + 1]) as f:
            st.pending = pending_uses(map(json.loads, f), block_pool.NONE_HASH)
    install(st, POLICIES.get(name), block_pool, kv_cache_manager, scheduler)
    out = os.environ.get("KVPOL_OUT")
    if out:
        out = os.path.abspath(out)

        def dump():
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as f:
                json.dump({"policy": name, **st.stats}, f)

        atexit.register(dump)


if __name__ == "__main__":
    install_from_env()
