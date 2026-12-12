"""Run upstream LLMServingSim unchanged on disk, logging allocator and scheduler decisions.

Run inside the upstream container from the upstream repo root:

    KVPROBE_OUT=outputs/kvplace/x.jsonl python - <serving args> < probe.py

Everything here is a runtime wrapper. No upstream file is edited, so each wrapper
below is also the list of places a real integration would have to touch.

Optional DFlash mode, KVPROBE_DFLASH=<json file>:
    {"acceptance_lengths": {"0": [3, 3, 3], "1": [2, 4, 3]},   committed tokens per round
     "draft_ms": {"1": 8, "2": 10},                            one block-draft forward, by batch size
     "draft_kv_bytes_per_token": 20480}                        external drafter KV added to each block
"""
import json
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())

from serving.core import kv_cache_manager as kvm          # noqa: E402
from serving.core import scheduler as sched_mod           # noqa: E402
from serving.core import trace_generator as tg            # noqa: E402
from serving.core.request import RequestStatus            # noqa: E402

OUT = os.environ.get("KVPROBE_OUT", "outputs/kvprobe.jsonl")
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
_log = open(OUT, "w")
_now = {"ns": None}
DFLASH = json.load(open(os.environ["KVPROBE_DFLASH"])) if os.environ.get("KVPROBE_DFLASH") else None


def emit(event, **fields):
    _log.write(json.dumps({"t_ns": _now["ns"], "event": event, **fields}) + "\n")
    _log.flush()


def id_range(blocks):
    ids = [b.block_id for b in blocks]
    return [ids[0], ids[-1], len(ids)] if ids else []


Manager = kvm.TieredKVCacheManager
_allocate = Manager.allocate_slots
_can_fit = Manager.can_fit_full_sequence


def allocate_slots(self, req, num_new_tokens, new_computed_blocks=None,
                   num_new_computed_tokens=0, num_lower_tier_tokens=0):
    hits = new_computed_blocks or []
    need_tokens = (req.num_computed_tokens + num_new_computed_tokens
                   + num_lower_tier_tokens + num_new_tokens)
    required = self._num_blocks_to_allocate(req, need_tokens, hits)
    free = self.npu_pool.get_num_free_blocks()
    result = _allocate(self, req, num_new_tokens, new_computed_blocks,
                       num_new_computed_tokens, num_lower_tier_tokens)
    held = self.req_to_blocks.get(req.id, [])
    emit("allocate", req=req.id, ok=result is not None, new_tokens=num_new_tokens,
         required_blocks=required, free_blocks=free, pool_blocks=self.npu_pool.num_blocks,
         shared_hit_blocks=id_range(hits), shared_hit_refcnt=sorted({b.ref_cnt for b in hits}),
         lower_tier_tokens=num_lower_tier_tokens,
         new_blocks=id_range(result or []), held_blocks=len(held))
    return result


def can_fit_full_sequence(self, req, new_computed_blocks=None,
                          num_new_computed_tokens=0, num_lower_tier_tokens=0):
    ok = _can_fit(self, req, new_computed_blocks, num_new_computed_tokens, num_lower_tier_tokens)
    if not ok:
        hits = new_computed_blocks or []
        total = max(req.num_tokens_reached,
                    req.num_computed_tokens + num_new_computed_tokens + num_lower_tier_tokens)
        emit("admission_deferred", req=req.id,
             required_blocks=self._num_blocks_to_allocate(req, total, hits),
             free_blocks=self.npu_pool.get_num_free_blocks(),
             shared_hit_blocks=id_range(hits))
    return ok


Manager.allocate_slots = allocate_slots
Manager.can_fit_full_sequence = can_fit_full_sequence

Scheduler = sched_mod.Scheduler
_schedule = Scheduler.schedule
_build = Scheduler._build_batch
_preempt = Scheduler._preempt_request
_done = Scheduler.add_done
_draft_for = Scheduler._draft_tokens_for


def schedule(self, current, *args, **kwargs):
    _now["ns"] = current
    return _schedule(self, current, *args, **kwargs)


def build_batch(self, current, sys_id, scheduled):
    members = [dict(req=r.id, tokens=n, kv_before=before, draft_tokens=r.num_spec_scheduled)
               for r, n, before in scheduled]
    batch = _build(self, current, sys_id, scheduled)
    emit("batch", batch=batch.batch_id, members=members, kv_load_bytes=getattr(batch, "load", None),
         npu_used_bytes=self.kv.npu_used_bytes(), free_blocks=self.kv.npu_pool.get_num_free_blocks())
    return batch


def preempt_request(self, req):
    emit("preempt", req=req.id, held_blocks=len(self.kv.req_to_blocks.get(req.id, [])),
         free_blocks=self.kv.npu_pool.get_num_free_blocks())
    return _preempt(self, req)


def add_done(self, id, sys_id, finish):
    batch = next((b for b in self.inflight if b.batch_id == id - 1), None)
    before = {}
    if batch is not None:
        before = {r.id: r.num_tokens_reached for r in batch.requests}
        if DFLASH and self.spec is not None:
            self.spec._kvprobe_queue = [
                r.id for r in batch.requests
                if r.status != RequestStatus.FINISHED and batch.spec_scheduled.get(r.id, 0)]
    result = _done(self, id, sys_id, finish)
    if batch is not None and batch not in self.inflight:
        _now["ns"] = finish
        emit("batch_done", batch=batch.batch_id,
             committed={r.id: r.num_tokens_reached - before[r.id] for r in batch.requests},
             finished=[r.id for r in batch.requests if r.status == RequestStatus.FINISHED])
    return result


Scheduler.schedule = schedule
Scheduler._build_batch = build_batch
Scheduler._preempt_request = preempt_request
Scheduler.add_done = add_done

if DFLASH:
    from serving.core import spec_decode

    _round = {}

    def draw(self, n_draft):
        queue = getattr(self, "_kvprobe_queue", [])
        if not queue or n_draft <= 0:
            return 0
        rid = queue.pop(0)
        lengths = DFLASH["acceptance_lengths"].get(str(rid), [])
        k = _round.get(rid, 0)
        _round[rid] = k + 1
        supplied = k < len(lengths)
        committed = lengths[k] if supplied else 1
        accepted = max(0, min(committed - 1, n_draft))
        emit("verify_round", req=rid, round=k, draft_tokens=n_draft, verifier_width=n_draft + 1,
             supplied_committed=committed, accepted=accepted, rejected=n_draft - accepted,
             off_trace=not supplied or accepted < committed - 1)
        return accepted

    spec_decode.AcceptanceModel.draw = draw

    def draft_tokens_for(self, req):
        n = _draft_for(self, req)
        return max(0, min(n, req.output - req.num_tokens_reached)) if n else 0

    Scheduler._draft_tokens_for = draft_tokens_for

    if DFLASH.get("draft_kv_bytes_per_token"):
        from serving.core import memory_model

        _parts = memory_model.MemoryModel._drafter_kv_parts

        def drafter_kv_parts(self, stack):
            return list(_parts(self, stack)) + [(int(DFLASH["draft_kv_bytes_per_token"]), 0)]

        memory_model.MemoryModel._drafter_kv_parts = drafter_kv_parts

    _generate = tg.generate_trace

    def generate_trace(batch, *args, **kwargs):
        data = _generate(batch, *args, **kwargs)
        spec = getattr(batch, "spec_scheduled", {}) or {}
        n = sum(1 for v in spec.values() if v > 0)
        if n and "draft_ms" in DFLASH:
            table = DFLASH["draft_ms"]
            ms = table.get(str(n), table[max(table, key=int)])
            rows = list(data.rows)
            at = sum(1 for r in rows if r[0] in ("kv_load", "kv_evict")) + 1
            rows.insert(at, ("dflash_draft", str(int(ms * 1e6)), "LOCAL", "0", "LOCAL", "0",
                             "LOCAL", "0", "NONE", "0", rows[at - 1][10]))
            data = data._replace(rows=rows) if hasattr(data, "_replace") else \
                type(data)(**{**data.__dict__, "rows": rows})
            emit("draft_charged", batch=batch.batch_id, requests=n, draft_ms=ms)
        return data

    tg.generate_trace = generate_trace
    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, "generate_trace", None) is _generate:
            mod.generate_trace = generate_trace

sys.argv = ["serving"] + sys.argv[1:]
runpy.run_module("serving", run_name="__main__")
