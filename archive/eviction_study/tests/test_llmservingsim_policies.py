import hashlib
import importlib
import json
import math
import re
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "examples" / "llmservingsim"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(HARNESS / "figures"))

import policies as pol            # noqa: E402
import policy_bench as bench      # noqa: E402
import simconfig as cfg           # noqa: E402


class Block:
    def __init__(self, block_hash=None):
        self.block_hash = block_hash


def cached(st, block_hash, depth, root=1, hits=0, parent=None):
    block = Block(block_hash)
    st.meta[block_hash] = pol.Meta(block_hash=block_hash, depth=depth, root=root, parent=parent,
                                   coarse_key=None, hits=hits)
    return block


def doc(st, root=1, freq=1, last=0, shared_depth=-1):
    st.docs[root] = pol.Doc(freq=freq, last=last, shared_depth=shared_depth)
    return st.docs[root]


def index_of(blocks):
    return {b.block_hash: b for b in blocks if b.block_hash is not None}


def test_empty_blocks_are_taken_before_any_cached_block():
    st = pol.State()
    free = [cached(st, 10, 0), Block(), cached(st, 11, 1), Block()]
    chosen = pol.select_victims(st, pol.POLICIES["slru"], free, index_of(free), 2)
    assert chosen == [free[1], free[3]]
    assert st.stats["evicted_cached"] == 0 and set(st.meta) == {10, 11}


def test_cached_victims_follow_the_policy_key_and_are_recorded():
    st = pol.State()
    free = [cached(st, 10, 0, hits=2), cached(st, 11, 1, hits=0), cached(st, 12, 2, hits=1)]
    chosen = pol.select_victims(st, pol.POLICIES["slru"], free, index_of(free), 2)
    assert chosen == [free[1], free[0]]
    assert st.stats["evicted_cached"] == 2 and st.stats["evicted_reused"] == 1
    assert set(st.meta) == {12}


def test_block_whose_hash_was_taken_over_counts_as_empty():
    st = pol.State()
    stale, live = cached(st, 10, 0), Block(10)
    chosen = pol.select_victims(st, pol.POLICIES["slru"], [stale], {10: live}, 1)
    assert chosen == [stale]
    assert st.stats["evicted_cached"] == 0 and 10 in st.meta


@pytest.mark.parametrize("name,reclaims", [("cost_idle_hole", True), ("cost_idle", False)])
def test_orphans_are_reclaimed_only_by_hole_policies(name, reclaims):
    st = pol.State(now=100)
    doc(st, root=1, last=90)
    doc(st, root=2, last=0)
    orphan = cached(st, 11, 1, root=1, parent=10)
    idle_head = cached(st, 20, 0, root=2)
    free = [idle_head, orphan]
    chosen = pol.select_victims(st, pol.POLICIES[name], free, index_of(free), 1)
    assert chosen == [orphan if reclaims else idle_head]
    assert st.stats["orphaned"] == int(reclaims)
    assert st.stats["evicted_cached"] == int(not reclaims)
    assert (11 in st.meta) == (not reclaims)


def test_greedy_dual_clock_rises_to_the_evicted_priority():
    st = pol.State()
    block = cached(st, 10, 0)
    st.meta[10].priority = 7.0
    pol.select_victims(st, pol.POLICIES["gdsf"], [block], index_of([block]), 1)
    assert st.clock == 7.0
    st2 = pol.State()
    block = cached(st2, 10, 0)
    st2.meta[10].priority = 7.0
    pol.select_victims(st2, pol.POLICIES["lfu"], [block], index_of([block]), 1)
    assert st2.clock == 0.0


def test_private_needs_two_requests_and_an_observed_shared_depth():
    st = pol.State()
    meta = pol.Meta(block_hash=1, depth=5, root=1, parent=None, coarse_key=None)
    assert not st.is_private(meta)
    doc(st, freq=1, shared_depth=3)
    assert not st.is_private(meta)
    doc(st, freq=2, shared_depth=-1)
    assert not st.is_private(meta)
    doc(st, freq=2, shared_depth=5)
    assert not st.is_private(meta)
    doc(st, freq=2, shared_depth=4)
    assert st.is_private(meta)


def test_candidate_order_private_then_unknown_then_known_by_frequency_tail_first():
    st = pol.State()
    doc(st, root=1, freq=5, shared_depth=3)
    doc(st, root=2, freq=2, shared_depth=3)
    doc(st, root=3, freq=1)

    def key(root, depth, hits=0, idx=0):
        meta = pol.Meta(block_hash=0, depth=depth, root=root, parent=None, coarse_key=None, hits=hits)
        return pol.k_candidate(st, meta, idx)

    private, once_seen = key(1, 9), key(3, 0)
    cold_tail, cold_head, hot_tail = key(2, 3), key(2, 0), key(1, 3)
    recomputed_hot = key(1, 2, hits=0)
    assert private < once_seen < cold_tail < cold_head < hot_tail < recomputed_hot
    assert key(3, 0, hits=1) > once_seen


def meta_for(block_hash, depth=0):
    return pol.Meta(block_hash=block_hash, depth=depth, root=block_hash, parent=None, coarse_key=None)


def test_oracle_evicts_never_used_again_before_farthest_next_use():
    st = pol.State(now=50, pending={1: [60], 2: [200], 3: []})
    keys = {h: pol.k_oracle(st, meta_for(h), 0) for h in (1, 2, 3)}
    assert keys[3] < keys[2] < keys[1]
    assert st.next_use(meta_for(3)) == math.inf and st.next_use(meta_for(4)) == math.inf


def test_oracle_counts_a_queued_request_as_the_most_urgent_use():
    st = pol.State(now=100, pending={1: [90], 2: [500]})
    assert pol.k_oracle(st, meta_for(2), 0) < pol.k_oracle(st, meta_for(1), 0)
    st.consume_use([1, 7], 90)
    assert st.next_use(meta_for(1)) == math.inf
    with pytest.raises(RuntimeError, match="not in the oracle's trace"):
        st.consume_use([2], 123)


def test_reuse_probability_survives_a_zero_gap():
    st = pol.State(now=10, mean_gap=5.0)
    doc(st, freq=2, last=10)
    st.docs[1].gap = 0.0
    assert pol.k_reuse_prob(st, meta_for(1), 0)[0] > 0


def test_failed_admission_rolls_the_arrival_back():
    st = pol.State(now=100)
    st.record_arrival(1)
    st.stats["requests"] = 1
    st.now = 300
    undo = st.record_arrival(1)
    undo()
    d = st.docs[1]
    assert (d.freq, d.last, d.gap, st.mean_gap) == (1, 100, None, None)


def test_whole_cut_chain_is_reclaimed_before_live_blocks_and_only_when_chosen():
    st = pol.State(now=100)
    doc(st, root=1, last=99)
    doc(st, root=2, last=0)
    child = cached(st, 11, 1, root=1, parent=10)
    grandchild = cached(st, 12, 2, root=1, parent=11)
    live = cached(st, 20, 0, root=2)
    free = [live, grandchild, child]
    chosen = pol.select_victims(st, pol.POLICIES["cost_idle_hole"], free, index_of(free), 1)
    assert chosen == [grandchild]
    assert st.stats["orphaned"] == 1 and set(st.meta) == {11, 20}
    head = cached(st, 10, 0, root=1)
    free = [live, child, head]
    chosen = pol.select_victims(st, pol.POLICIES["cost_idle_hole"], free, index_of(free), 1)
    assert chosen == [live] and st.stats["orphaned"] == 1


def test_arrival_updates_frequency_gap_and_mean_gap():
    st = pol.State(now=100)
    st.record_arrival(1)
    st.stats["requests"] = 1
    st.now = 300
    st.record_arrival(1)
    d = st.docs[1]
    assert (d.freq, d.last, d.gap) == (2, 300, 200)
    assert st.mean_gap == 300


def test_host_backed_uses_the_coarse_key():
    st = pol.State(host_has=lambda key: key == 99)
    meta = pol.Meta(block_hash=1, depth=0, root=1, parent=None, coarse_key=99)
    assert st.host_backed(meta)
    meta.coarse_key = None
    assert not st.host_backed(meta)
    assert not pol.State().host_backed(pol.Meta(block_hash=1, depth=0, root=1, parent=None, coarse_key=99))


def test_future_uses_are_sorted_per_block():
    rows = [{"input_tok_ids": list(range(32)), "arrival_time_ns": 9},
            {"input_tok_ids": list(range(16)) + list(range(100, 116)), "arrival_time_ns": 3}]
    future = pol.pending_uses(rows, none_hash=0)
    shared = pol.chain_hashes(list(range(16)), 0)[0]
    assert future[shared] == [3, 9]
    assert len(future) == 3


def test_every_policy_key_is_totally_ordered_by_free_index():
    st = pol.State(now=10)
    doc(st, freq=3, last=5, shared_depth=4)
    meta = pol.Meta(block_hash=1, depth=2, root=1, parent=None, coarse_key=None)
    for name, policy in pol.POLICIES.items():
        assert policy.key(st, meta, 0) < policy.key(st, meta, 1), name


@pytest.fixture
def upstream():
    if not (cfg.UPSTREAM / "serving" / "core" / "block_pool.py").exists():
        pytest.skip("upstream LLMServingSim checkout not found")
    sys.path.insert(0, str(cfg.UPSTREAM))
    try:
        mods = [importlib.import_module(f"serving.core.{m}")
                for m in ("block_pool", "kv_cache_manager", "scheduler")]
    except ImportError as e:
        pytest.skip(f"upstream not importable: {e}")
    finally:
        sys.path.remove(str(cfg.UPSTREAM))
    return mods


@pytest.fixture
def installed(upstream):
    """Install one policy at a time; a later call replaces the earlier installation."""
    active = []

    def do_install(policy_name):
        while active:
            pol.uninstall(active.pop())
        st = pol.State()
        active.append(pol.install(st, pol.POLICIES.get(policy_name), *upstream))
        return st

    yield do_install
    while active:
        pol.uninstall(active.pop())


class Req:
    next_id = 0

    def __init__(self, prompt, output=(), arrival=0):
        Req.next_id += 1
        self.id = Req.next_id
        self.arrival = arrival
        self.input_hash_ids = list(prompt)
        self.output_hash_ids = list(output)
        self.original_input = len(prompt)
        self.num_computed_tokens = 0
        self.num_tokens_reached = len(prompt)
        self.block_hashes = None
        self.storage_hit_pool = None
        self.storage_hit_blocks = 0


def manager(upstream, gpu_blocks, host_blocks=0):
    block_pool, kvm, _ = upstream
    block_bytes = 16 * 128 * 1024
    gpu = block_pool.BlockPool(block_pool.Device.NPU, gpu_blocks, 16, block_bytes)
    host = [block_pool.BlockPool(block_pool.Device.CPU, host_blocks, pol.HOST_BLOCK_TOKENS,
                                 16 * block_bytes)] if host_blocks else []
    return kvm.TieredKVCacheManager(16, gpu, host)


def admit(mgr, req):
    blocks, gpu_hit, host_hit = mgr.get_computed_blocks(req)
    new_tokens = req.num_tokens_reached - gpu_hit - host_hit
    if mgr.allocate_slots(req, new_tokens, blocks, gpu_hit, host_hit) is None:
        return None
    req.num_computed_tokens = req.num_tokens_reached
    mgr.cache_blocks(req, req.num_tokens_reached)
    return gpu_hit


def serve(mgr, prompt, arrival=0):
    req = Req(prompt, arrival=arrival)
    gpu_hit = admit(mgr, req)
    assert gpu_hit is not None
    mgr.free(req)
    return gpu_hit


def pool_snapshot(pool):
    return ([b.block_id for b in pool.free_block_queue.get_all_free_blocks()],
            sorted((h, b.block_id) for h, b in pool.cached_block_hash_to_block.items()),
            [b.ref_cnt for b in pool.blocks])


DOC_A = list(range(1000, 1064))
DOC_B = list(range(2000, 2064))
DOC_C = list(range(3000, 3064))


def test_chain_hashes_are_a_prefix_of_upstream_input_plus_output_chain(upstream):
    block_pool, kvm, _ = upstream
    req = Req(DOC_A + list(range(40)), output=range(9000, 9030))
    ours = pol.chain_hashes(req.input_hash_ids, block_pool.NONE_HASH)
    theirs = kvm.request_block_hashes(req, 16)
    assert len(ours) == 6 and len(theirs) == 8 and theirs[:6] == ours


def test_uninstall_restores_upstream(upstream):
    block_pool, kvm, scheduler = upstream
    targets = [(block_pool.BlockPool, "get_new_blocks"), (block_pool.BlockPool, "touch"),
               (kvm.TieredKVCacheManager, "allocate_slots"), (scheduler.Scheduler, "schedule")]
    before = [getattr(cls, name) for cls, name in targets]
    originals = pol.install(pol.State(), pol.POLICIES["lfu"], *upstream)
    assert all(getattr(cls, name) is not fn for (cls, name), fn in zip(targets, before))
    pol.uninstall(originals)
    assert all(getattr(cls, name) is fn for (cls, name), fn in zip(targets, before))


def test_hooks_track_documents_hits_and_shared_depth(upstream, installed):
    st = installed("lfu")
    mgr = manager(upstream, 16)
    assert serve(mgr, DOC_A) == 0
    assert serve(mgr, DOC_A) == 48
    root = pol.chain_hashes(DOC_A, upstream[0].NONE_HASH)[0]
    assert st.docs[root].freq == 2 and st.docs[root].shared_depth == 2
    assert sorted(m.depth for m in st.meta.values()) == [0, 1, 2, 3]
    assert [m.hits for m in sorted(st.meta.values(), key=lambda m: m.depth)] == [1, 1, 1, 0]
    assert st.stats["requests"] == 2
    assert st.stats["prompt_tokens"] == 128 and st.stats["gpu_hit_tokens"] == 48


def test_lfu_keeps_the_popular_document_where_upstream_evicts_it(upstream, installed):
    def hit_on_a_after_pressure(policy_name):
        installed(policy_name)
        mgr = manager(upstream, 8)
        serve(mgr, DOC_B)
        serve(mgr, DOC_B)
        serve(mgr, DOC_A)
        serve(mgr, DOC_C)
        return serve(mgr, DOC_B)

    assert hit_on_a_after_pressure("upstream") == 0
    assert hit_on_a_after_pressure("lfu") == 48


def test_summarize_reads_one_run(tmp_path):
    base = tmp_path / "run"
    base.with_suffix(".csv").write_text(
        "request id,TTFT,latency,queuing_delay,end_time\n0,2000000,9000000,1000000,9000000\n"
        "1,4000000,5000000,0,7000000\n")
    base.with_suffix(".stats.json").write_text(json.dumps(
        dict(policy="lfu", prompt_tokens=200, gpu_hit_tokens=50, host_hit_tokens=20)))
    events = [dict(event="allocate", pool_blocks=640), dict(event="batch", kv_load_bytes=7),
              dict(event="batch", kv_load_bytes=None), dict(event="preempt"),
              dict(event="verify_round", off_trace=False), dict(event="verify_round", off_trace=True)]
    base.with_suffix(".jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    row = bench.summarize(base)
    assert (row["finished"], row["ttft_mean"], row["ttft_p95"], row["makespan_ms"]) == (2, 3.0, 4.0, 9.0)
    assert (row["gpu_hit"], row["host_hit"]) == (0.25, 0.1)
    assert (row["preemptions"], row["kv_load_bytes"], row["pool_blocks"]) == (1, 7, 640)
    assert (row["verify_rounds"], row["off_trace_rounds"]) == (2, 1)
    assert "policy" not in row


TRACE = (DOC_A, DOC_B, DOC_A, DOC_C, DOC_B, DOC_A + DOC_C, DOC_C, DOC_A)


def test_upstream_mode_leaves_the_pool_exactly_as_unhooked_upstream(upstream, installed):
    def run():
        mgr = manager(upstream, 10, host_blocks=2)
        hits = [serve(mgr, prompt) for prompt in TRACE]
        return hits, pool_snapshot(mgr.npu_pool), pool_snapshot(mgr.lower_pools[0])

    plain = run()
    st = installed("upstream")
    assert run() == plain
    assert st.stats["requests"] == len(TRACE) and st.stats["evicted_cached"] > 0


@pytest.mark.parametrize("name", sorted(pol.POLICIES))
def test_every_policy_keeps_the_pool_consistent(upstream, installed, name):
    st = installed(name)
    if name == "oracle":
        rows = [{"input_tok_ids": prompt, "arrival_time_ns": i} for i, prompt in enumerate(TRACE)]
        st.pending = pol.pending_uses(rows, upstream[0].NONE_HASH)
    mgr = manager(upstream, 10)
    for i, prompt in enumerate(TRACE):
        st.now = i
        serve(mgr, prompt, arrival=i)
    pool = mgr.npu_pool
    index = pool.cached_block_hash_to_block
    assert pool.get_num_free_blocks() == pool.num_blocks
    assert all(b.ref_cnt == 0 for b in pool.blocks)
    assert all(b.block_hash == h for h, b in index.items())
    assert set(st.meta) == set(index)
    total_blocks = sum(len(prompt) // 16 for prompt in TRACE)
    assert st.stats["allocations"] == total_blocks - st.stats["gpu_hit_tokens"] // 16
    assert 0 < st.stats["evicted_cached"] + st.stats["orphaned"] <= st.stats["allocations"]
    if name == "oracle":
        assert not any(st.pending.values())


def test_oracle_beats_upstream_on_the_trace(upstream, installed):
    def hits(name):
        st = installed(name)
        rows = [{"input_tok_ids": prompt, "arrival_time_ns": i} for i, prompt in enumerate(TRACE)]
        st.pending = pol.pending_uses(rows, upstream[0].NONE_HASH)
        mgr = manager(upstream, 10)
        for i, prompt in enumerate(TRACE):
            st.now = i
            serve(mgr, prompt, arrival=i)
        return st.stats["gpu_hit_tokens"]

    assert hits("oracle") > hits("upstream")


def test_resuming_request_does_not_count_as_a_reuse_of_its_own_blocks(upstream, installed):
    st = installed("candidate")
    mgr = manager(upstream, 16)
    req = Req(DOC_A)
    assert admit(mgr, req) == 0
    mgr.free(req)
    req.num_computed_tokens = 0
    assert admit(mgr, req) == 48
    root = pol.chain_hashes(DOC_A, upstream[0].NONE_HASH)[0]
    assert all(m.hits == 0 for m in st.meta.values())
    assert st.docs[root].freq == 1 and st.docs[root].shared_depth == -1
    assert st.stats["requests"] == 1 and st.stats["readmissions"] == 1


def test_refused_admission_leaves_document_statistics_untouched(upstream, installed):
    st = installed("lfu")
    mgr = manager(upstream, 4)
    holder = Req(DOC_A)
    assert admit(mgr, holder) == 0
    assert admit(mgr, Req(DOC_B)) is None
    root_b = pol.chain_hashes(DOC_B, upstream[0].NONE_HASH)[0]
    assert st.docs[root_b].freq == 0 and st.stats["requests"] == 1


def test_host_key_matches_upstream_and_marks_host_backed_blocks(upstream, installed):
    st = installed("host_first")
    mgr = manager(upstream, 64, host_blocks=4)
    long_doc = list(range(5000, 5000 + 2 * pol.HOST_BLOCK_TOKENS + 32))
    serve(mgr, long_doc)
    hashes = pol.chain_hashes(long_doc, upstream[0].NONE_HASH)
    host = mgr.lower_pools[0]
    by_depth = {m.depth: m for m in st.meta.values()}
    for depth in (0, 15, 16, 31):
        assert by_depth[depth].coarse_key == mgr._coarse_hash(hashes, host, depth // 16)
        assert st.host_backed(by_depth[depth])
    assert by_depth[32].coarse_key is None and not st.host_backed(by_depth[32])


def test_allocation_larger_than_free_raises_upstream_error(upstream, installed):
    installed("lfu")
    block_pool = upstream[0]
    pool = block_pool.BlockPool(block_pool.Device.NPU, 2, 16, 1024)
    with pytest.raises(RuntimeError, match="cannot get"):
        pool.get_new_blocks(3)


def test_wrong_block_size_is_rejected(upstream, installed):
    installed("lfu")
    block_pool, kvm, _ = upstream
    gpu = block_pool.BlockPool(block_pool.Device.NPU, 4, 32, 1024)
    with pytest.raises(RuntimeError, match="16-token blocks"):
        kvm.TieredKVCacheManager(32, gpu, [])


GOLDEN = {
    (("seed", 1), ("n", 600)): "b10de3d3f711a074",
    (("seed", 11), ("n", 600)): "7070767c67065f16",
    (("seed", 11), ("n", 600), ("alpha", 0.6)): "d71c35ca689609c7",
    (("seed", 12), ("n", 600), ("shift", True)): "7e4d06df99ae425f",
    (("seed", 3), ("n", 50), ("docs", 8), ("rate", 2.0)): "63e3c845eb6d0069",
}


@pytest.mark.parametrize("params,digest", GOLDEN.items())
def test_workloads_behind_the_archived_results_are_reproduced(params, digest):
    rows, rounds = bench.Workload(**dict(params)).generate()
    blob = json.dumps([rows, rounds], sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest()[:16] == digest


def test_workload_shape():
    wl = bench.Workload(seed=5, docs=8, n=40)
    rows, rounds = wl.generate()
    assert len(rows) == 40 and sorted(rounds) == sorted(str(i) for i in range(40))
    arrivals = [r["arrival_time_ns"] for r in rows]
    assert arrivals == sorted(arrivals)
    for i, row in enumerate(rows):
        doc_tokens = row["input_toks"] - cfg.QUESTION_TOKENS
        assert doc_tokens in bench.DOC_TOKENS and doc_tokens % cfg.BLOCK_TOKENS == 0
        assert len(row["input_tok_ids"]) == row["input_toks"]
        assert len(row["output_tok_ids"]) == row["output_toks"]
        assert sum(rounds[str(i)]) == row["output_toks"] - 1
        assert all(1 <= c <= bench.ROUND_WIDTH for c in rounds[str(i)])
    same_doc = [r for r in rows if r["doc"] == rows[0]["doc"]]
    assert len(same_doc) > 1
    shared = same_doc[0]["input_tok_ids"][:-cfg.QUESTION_TOKENS]
    assert all(r["input_tok_ids"][:-cfg.QUESTION_TOKENS] == shared for r in same_doc)
    private = [tuple(r["input_tok_ids"][-cfg.QUESTION_TOKENS:]) for r in rows]
    assert len(set(private)) == len(rows)


def test_tag_distinguishes_every_workload_parameter():
    base = bench.Workload(seed=1)
    variants = [bench.Workload(seed=2), bench.Workload(1, docs=8), bench.Workload(1, n=10),
                bench.Workload(1, alpha=0.6), bench.Workload(1, rate=2.0), bench.Workload(1, shift=True)]
    assert len({base.tag, *(v.tag for v in variants)}) == 7


def test_cluster_memory_leaves_exactly_the_requested_blocks():
    for blocks, block_bytes in ((135, cfg.TARGET_BLOCK_BYTES), (640, bench.BLOCK_BYTES)):
        gpu = cfg.cluster(blocks, block_bytes)["nodes"][0]["instances"][0]["npu_mem"]
        assert (gpu["mem_size"] * 2**30 - cfg.WEIGHT_BYTES) // block_bytes == blocks
    assert cfg.TARGET_BLOCK_BYTES == 2 * 2**20
    assert bench.BLOCK_BYTES == 2_424_832


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))
    assert bench.percentile(values, 50) == 50 and bench.percentile(values, 95) == 95
    assert bench.percentile([7], 95) == 7 and bench.percentile([3, 1, 2], 100) == 3
    assert bench.percentile([3, 1, 2], 0) == 1


def test_docker_command_enables_host_tier_only_with_a_link():
    wl = bench.Workload(seed=1, n=20)
    without = bench.docker_command("lfu", wl, "c.json", "none", "o", "rid")
    with_link = bench.docker_command("lfu", wl, "c.json", "pcie", "o", "rid")
    assert "--prefix-storage" not in without
    assert with_link[with_link.index("--prefix-storage") + 1] == "CPU"
    assert "KVPOL_POLICY=lfu" in without and without[without.index("--num-reqs") + 1] == "20"


def test_metric_is_nan_on_failure_or_dropped_requests():
    ok = dict(exit=0, finished=10, ttft_mean=2.0)
    assert bench.metric([ok, dict(ok, ttft_mean=4.0)]) == "3.000"
    assert bench.metric([ok, dict(exit=124)]) == "nan"
    assert bench.metric([ok, dict(ok, exit=bench.INCOMPLETE_EXIT)]) == "nan"


def test_jobs_cover_the_full_cross_product():
    a = bench.parse_args(["run", "--policies", "lfu,oracle", "--seeds", "1,2", "--cap", "384,640",
                          "--host", "pcie,nvlink", "--host-gb", "2,512", "--n", "600"])
    jobs = bench.jobs_for(a)
    assert len(jobs) == 32 and len(set(jobs)) == 32
    assert all(wl.n == 600 and isinstance(host_gb, float) for _, wl, _, _, host_gb in jobs)


def test_sweep_and_figures_only_name_registered_policies():
    known = set(pol.POLICIES) | {pol.UPSTREAM}
    sweep = (HARNESS / "sweep.sh").read_text()
    named = {p for group in re.findall(r"POLS:-([\w,]+)", sweep) for p in group.split(",")}
    assert named and named <= known
    figures = importlib.import_module("build_policy_figures")
    assert set(figures.NAMES) == known
