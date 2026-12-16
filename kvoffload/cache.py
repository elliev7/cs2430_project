"""
cache.py -- host-memory KV offload for DFlash's Transformers backend.

How it plugs in: dflash.model.dflash_generate builds its two caches through the
module-level helper `_make_cache(config)`. `install()` swaps that helper so the
*target* (verifier) cache becomes one of the arms below, while the drafter
cache stays a stock on-GPU DynamicCache. No edits to the DFlash repo.

Arms (names are defined in arms.py)
  all_gpu            stock DynamicCache, everything in GPU memory (baseline)
  hf_roundtrip_copy  transformers' built-in offloading DynamicCache: every forward
                     copies each layer's full KV in (H2D) AND back out (D2H),
                     including the speculative block that is later rejected
  copy_on_demand     host-resident prefix, 1 staging slot, no prefetch: each
                     offloaded layer's prefix is copied in when the layer needs it
                     (the step stalls on the copy)
  copy_prefetch      host-resident prefix, N staging slots: layers are copied in
                     ahead of use (layer-ahead pipelining), and the first N copies
                     start at the verify->draft boundary so they overlap the
                     drafter's forward
  zerocopy           no staging slots and no H2D copies: the offloaded layers' KV
                     lives in pinned host memory that is mapped into the GPU
                     address space (hostmem.py), and the attention kernel reads it
                     in place over the link. New tokens are written straight into
                     the host buffer. h2d_bytes then counts bytes the kernel read
                     in place (= link traffic).

What copy_on_demand and copy_prefetch do differently from hf_roundtrip_copy
  * Canonical copy of the accepted prefix lives in pinned host memory and is
    append-only, so old tokens are never written back again.
  * New KV (the 16-token speculative block) lands in a small GPU tail.
    DFlash's crop() trims rejected tokens from that tail, so rejected KV never
    crosses the link (writeback suppression). Only accepted tokens beyond
    `tail_keep` are flushed D2H, in chunks of >= `flush_chunk`.
  * The GPU holds `num_slots` reusable staging buffers instead of one buffer
    per layer, so the KV footprint on the GPU is ~num_slots/num_layers of all_gpu.
  * `resident_layers` keeps R layers' history on the GPU: this is the
    offload-fraction knob for the break-even sweep. `resident_mode` picks the
    placement (copy_prefetch; zerocopy takes only the static ones):
      first             layers 0..R-1, fixed (prefix split; gives the prefetch pipeline slack)
      last              layers L-R..L-1, fixed (gives none)
      interleaved       R layers spread evenly with layer 0 kept, fixed (resident_set()), so
                        each offloaded layer's fetch hides behind the resident layers before it
      rotate_fullcopy   rotation (Pie) with a full CPU copy. Every layer is offloaded, and the
                        GPU holds R layers' history in buffers plus `num_slots` spare buffers.
                        A layer held in CPU memory is fetched into a spare buffer ahead of its
                        turn; when it runs, the layer that ran just before it (the one needed
                        furthest away) gives up its buffer. Starts from the interleaved set.
                        flush() keeps every layer's CPU copy current, so an evicted layer's
                        GPU copy is simply dropped.
      rotate_writeback  the same rotation, but each evicted layer's history is also written
                        back whole to its host buffer, on a second stream; the next fetch into
                        that GPU buffer, or of that layer, waits for the write-back.

Host buffers are preallocated to `max_len` tokens per layer. Batch size 1 and
full-attention targets (Qwen3, Llama) are required and checked.
"""

from __future__ import annotations

import contextlib
import dataclasses

import torch
from transformers import DynamicCache
from transformers.cache_utils import Cache, DynamicLayer

from kvoffload.arms import ARMS, canonical



# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class OffloadStats:
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    h2d_copies: int = 0
    d2h_copies: int = 0
    suppressed_bytes: int = 0  # rejected KV that never crossed the link
    zc_read_bytes: int = 0     # zerocopy: bytes attention read in place from host memory
    boundaries: int = 0        # number of crop() calls (~ verify steps + 1)
    swaps: int = 0             # rotation: layers brought back onto the GPU into a spare buffer
    writeback_bytes: int = 0   # rotate_writeback: evicted layers' history written back to host

    def reset(self):
        for f in dataclasses.fields(self):
            setattr(self, f.name, 0)

    def as_dict(self):
        return dataclasses.asdict(self)


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _stream_ctx(stream):
    return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()


# Pinned host buffers and GPU staging slots are pooled across generate() calls,
# because cudaHostAlloc of several GB per prompt is slow. Generations run one
# at a time, and every cache synchronizes before reusing the pool.
_POOL: dict = {}


def free_pool():
    _POOL.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _pooled(key, factory):
    buf = _POOL.get(key)
    if buf is None:
        buf = factory()
        _POOL[key] = buf
    return buf


def _kv_geometry(config):
    cfg = config.get_text_config(decoder=True)
    num_layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types and any(t != "full_attention" for t in layer_types):
        raise NotImplementedError("full-attention targets only (Qwen3, Llama)")
    return num_layers, kv_heads, head_dim


def kv_bytes_per_token(config, dtype=torch.bfloat16) -> int:
    """K+V bytes per token summed over all layers (Qwen3-8B bf16: 147,456)."""
    num_layers, kv_heads, head_dim = _kv_geometry(config)
    return 2 * num_layers * kv_heads * head_dim * torch.empty((), dtype=dtype).element_size()


# ---------------------------------------------------------------------------
# Arm: hf_roundtrip_copy (transformers' built-in offloading, with byte counters)
# ---------------------------------------------------------------------------

class _CountingDynamicLayer(DynamicLayer):
    """DynamicLayer whose offload()/prefetch() count bytes moved."""

    stats: OffloadStats | None = None

    def offload(self):
        if self.is_initialized and self.keys.device.type != "cpu" and self.stats is not None:
            self.stats.d2h_bytes += _nbytes(self.keys) + _nbytes(self.values)
            self.stats.d2h_copies += 2
        super().offload()

    def prefetch(self):
        if self.is_initialized and self.keys.device != self.device and self.stats is not None:
            self.stats.h2d_bytes += _nbytes(self.keys) + _nbytes(self.values)
            self.stats.h2d_copies += 2
        super().prefetch()


def _make_hf_offload_cache(config, stats):
    num_layers, _, _ = _kv_geometry(config)
    layers = []
    for _ in range(num_layers):
        layer = _CountingDynamicLayer()
        layer.stats = stats
        layers.append(layer)
    return Cache(layers=layers, offloading=True, offload_only_non_sliding=False)


# ---------------------------------------------------------------------------
# Arms: copy_on_demand / copy_prefetch
# ---------------------------------------------------------------------------

class StaticStep:
    """CUDA-graph capture state (step_opt.GraphTarget). While `STATIC` is set, cache layers write
    new tokens at device-side positions `idx` ([q] long, = start + arange(q)) with index_copy_ and
    return fixed-length views of the first `L` rows (L = bucketed length), so nothing in update()
    depends on a Python int that changes per step. `mask` is the folded attention mask
    [1, 1, n_rep * q, L] built once per forward from `idx`. Python-side lengths are advanced by
    the runner after each replay (layer.advance)."""

    def __init__(self, idx, L, mask):
        self.idx, self.L, self.mask = idx, L, mask


STATIC = None


class PreallocLayer(DynamicLayer):
    """Resident layer with fixed [B, H, max_len, D] buffers: update() writes new
    tokens in place and returns narrow views, crop() just moves the length. No
    per-step torch.cat (DynamicLayer re-copies the whole layer every step).
    Costs max_len of HBM per layer up front instead of growing with the context."""

    def __init__(self, max_len: int):
        super().__init__()
        self.max_len = max_len
        self.n = 0

    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        b, h, _, d = key_states.shape
        # zeros, not empty: a CUDA-graph step attends over padded rows with weight 0, and 0 * NaN-garbage = NaN
        self.buf_k = key_states.new_zeros((b, h, self.max_len, d))
        self.buf_v = value_states.new_zeros((b, h, self.max_len, d))
        self.keys, self.values = self.buf_k[:, :, :0], self.buf_v[:, :, :0]
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if STATIC is not None:  # graph capture/replay: fixed-address, device-side position
            self.buf_k.index_copy_(2, STATIC.idx, key_states)
            self.buf_v.index_copy_(2, STATIC.idx, value_states)
            return self.buf_k[:, :, :STATIC.L], self.buf_v[:, :, :STATIC.L]
        t = key_states.shape[-2]
        if self.n + t > self.max_len:
            raise RuntimeError(f"sequence {self.n + t} exceeds max_len {self.max_len}; raise --max-len")
        self.buf_k[:, :, self.n:self.n + t].copy_(key_states)
        self.buf_v[:, :, self.n:self.n + t].copy_(value_states)
        self.n += t
        self.keys, self.values = self.buf_k[:, :, :self.n], self.buf_v[:, :, :self.n]
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self.n if self.is_initialized else 0

    def advance(self, t: int) -> None:
        """After a CUDA-graph replay wrote t tokens at [n, n + t)."""
        self.n += t
        self.keys, self.values = self.buf_k[:, :, :self.n], self.buf_v[:, :, :self.n]

    def reset(self) -> None:
        """Reuse the same fixed buffers for a new generation (graphs hold their addresses)."""
        self.n = 0
        if self.is_initialized:
            self.keys, self.values = self.buf_k[:, :, :0], self.buf_v[:, :, :0]

    def get_max_length(self) -> int:
        return self.max_len

    def crop(self, tokens_to_remove: int) -> None:
        if not self.is_initialized:
            return
        if tokens_to_remove > 0:  # legacy semantics: absolute target length
            if tokens_to_remove >= self.n:
                return
            tokens_to_remove = self.n - tokens_to_remove
        self.n = max(0, self.n - abs(tokens_to_remove))
        self.keys, self.values = self.buf_k[:, :, :self.n], self.buf_v[:, :, :self.n]


class HostOffloadLayer(DynamicLayer):
    """One layer's KV: accepted prefix [0, host_len) in pinned host memory
    (layout [S, B, H, D] so any token range is one contiguous memcpy), recent
    tokens [host_len, host_len + t) in a GPU tail (layout [B, H, t, D])."""

    def __init__(self, cache: "OffloadedKVCache", layer_idx: int, ordinal: int):
        super().__init__()
        self.cache = cache
        self.layer_idx = layer_idx
        self.ordinal = ordinal  # index among offloaded layers
        self.host_len = 0
        self.host_k, self.host_v = cache._host_buffers(layer_idx)
        self.tail_k = self.tail_v = None
        self.tail_on_host = 0  # zerocopy: tail tokens [0, tail_on_host) are already mirrored in host_k/v

    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        b, h, _, d = key_states.shape
        assert b == self.cache.bsz, "batch size must be 1"
        self.tail_k = key_states.new_empty((b, h, 0, d))
        self.tail_v = value_states.new_empty((b, h, 0, d))
        self.keys, self.values = self.tail_k, self.tail_v
        self.is_initialized = True

    def get_seq_length(self) -> int:
        if not self.is_initialized:
            return 0
        return self.host_len + self.tail_k.shape[-2]

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if STATIC is not None:  # graph mode, zerocopy: everything lives in the mapped host buffer
            assert self.cache.zerocopy and not self.cache.split_attn
            self.host_k.index_copy_(0, STATIC.idx, key_states.permute(2, 0, 1, 3))  # [q, B, H, D]
            self.host_v.index_copy_(0, STATIC.idx, value_states.permute(2, 0, 1, 3))
            return (self.host_k[:STATIC.L].permute(1, 2, 0, 3), self.host_v[:STATIC.L].permute(1, 2, 0, 3))
        self.tail_k = torch.cat([self.tail_k, key_states], dim=-2)
        self.tail_v = torch.cat([self.tail_v, value_states], dim=-2)
        self.keys, self.values = self.tail_k, self.tail_v

        h, t = self.host_len, self.tail_k.shape[-2]
        if self.cache.zerocopy:
            if h + t > self.host_k.shape[0]:
                raise RuntimeError(f"sequence {h + t} exceeds max_len {self.host_k.shape[0]}; raise --max-len")
            if h == 0 and key_states.shape[-2] > self.cache.prefill_flush_threshold:
                # Prefill: attend on the HBM K/V we just computed (nothing is read from
                # host); flush() writes the prefix to host once, right after this.
                self.tail_on_host = 0
                return self.tail_k, self.tail_v
            if self.cache.split_attn:
                # Split attention: the tail stays in HBM, the host holds only [0, h).
                # The attention function reads the host prefix and the HBM tail as two
                # calls and merges them by log-sum-exp (split_attention_forward).
                _SPLIT_PENDING.clear()  # at most one layer is between update() and attention
                if h > 0:
                    _SPLIT_PENDING[id(self.tail_k)] = (self.host_k[:h].permute(1, 2, 0, 3),
                                                       self.host_v[:h].permute(1, 2, 0, 3))
                    nbytes = 2 * _nbytes(self.host_k[:h])
                    self.cache.stats.zc_read_bytes += nbytes
                    self.cache.stats.h2d_bytes += nbytes
                return self.tail_k, self.tail_v
            # No slot: append the tail into the host buffer itself and hand the
            # kernel a view of host memory [0, h + t). Rejected tokens are simply
            # overwritten on the next update (host_len rolls back in crop()).
            self.host_k[h:h + t].copy_(self.tail_k.permute(2, 0, 1, 3))
            self.host_v[h:h + t].copy_(self.tail_v.permute(2, 0, 1, 3))
            self.tail_on_host = t
            total = h + t
            nbytes = 2 * _nbytes(self.host_k[:total])
            self.cache.stats.zc_read_bytes += nbytes
            self.cache.stats.h2d_bytes += nbytes
            return self.host_k[:total].permute(1, 2, 0, 3), self.host_v[:total].permute(1, 2, 0, 3)
        slot_k, slot_v = self.cache._slot_of(self.ordinal)
        if h + t > slot_k.shape[0]:
            raise RuntimeError(f"sequence {h + t} exceeds max_len {slot_k.shape[0]}; raise --max-len")
        # slot[0:h] already holds the prefix (fetched on the side stream; the
        # cache made the compute stream wait for it). Append the GPU tail.
        slot_k[h:h + t].copy_(self.tail_k.permute(2, 0, 1, 3))
        slot_v[h:h + t].copy_(self.tail_v.permute(2, 0, 1, 3))
        total = h + t
        return slot_k[:total].permute(1, 2, 0, 3), slot_v[:total].permute(1, 2, 0, 3)

    def advance(self, t: int) -> None:
        """After a CUDA-graph replay (zerocopy, empty tail) wrote t tokens at host [host_len, host_len + t)."""
        self.host_len += t

    def crop(self, tokens_to_remove: int) -> None:
        if not self.is_initialized:
            return
        current = self.get_seq_length()
        if tokens_to_remove > 0:  # legacy semantics: absolute target length
            if tokens_to_remove >= current:
                return
            n = current - tokens_to_remove
        else:
            n = -tokens_to_remove
        if n == 0:
            return
        t = self.tail_k.shape[-2]
        stats = self.cache.stats
        c = self.cache
        per_tok = 2 * c.bsz * c.kv_heads * c.head_dim * self.tail_k.element_size()
        if n <= t:
            # Rejected speculative tokens: they only ever lived on the GPU.
            stats.suppressed_bytes += n * per_tok
            self.tail_k = self.tail_k[..., : t - n, :]
            self.tail_v = self.tail_v[..., : t - n, :]
            self.tail_on_host = min(self.tail_on_host, t - n)
        else:
            stats.suppressed_bytes += t * per_tok
            self.tail_k = self.tail_k[..., :0, :]
            self.tail_v = self.tail_v[..., :0, :]
            self.tail_on_host = 0
            self.host_len -= n - t  # host data is append-only; rolling back is free
            self.cache._truncate_slot_validity(self.ordinal, self.host_len)
        self.keys, self.values = self.tail_k, self.tail_v

    def flush(self, keep: int, min_chunk: int) -> None:
        """Write the oldest accepted tail tokens to host, keeping `keep` on GPU.
        Caller must have made the side stream wait on the compute stream."""
        if not self.is_initialized:
            return
        n = self.tail_k.shape[-2] - keep
        if n <= 0 or n < min_chunk:
            return
        if self.host_len + n > self.host_k.shape[0]:
            raise RuntimeError("host buffer full; raise --max-len")
        cache = self.cache
        if cache.zerocopy:
            if self.tail_on_host < n:
                # Prefill or split-attention tail: tokens live only in HBM so far. One D2H
                # write on the compute stream (DMA via cpu_view on a mapped buffer), so
                # attention enqueued afterwards sees them.
                dst_k = getattr(self.host_k, "cpu_view", self.host_k)
                dst_v = getattr(self.host_v, "cpu_view", self.host_v)
                src_k = self.tail_k[..., :n, :].permute(2, 0, 1, 3).contiguous()  # [n, B, H, D]
                src_v = self.tail_v[..., :n, :].permute(2, 0, 1, 3).contiguous()
                dst_k[self.host_len:self.host_len + n].copy_(src_k, non_blocking=True)
                dst_v[self.host_len:self.host_len + n].copy_(src_v, non_blocking=True)
                cache.stats.d2h_bytes += _nbytes(src_k) + _nbytes(src_v)
                cache.stats.d2h_copies += 2
            # else update() already mirrored tail[0:n] at host [host_len, host_len + n)
            self.tail_on_host = max(0, self.tail_on_host - n)
            self.host_len += n
            self.tail_k = self.tail_k[..., n:, :]
            self.tail_v = self.tail_v[..., n:, :]
            self.keys, self.values = self.tail_k, self.tail_v
            return
        side = cache.side
        with _stream_ctx(side):
            src_k = self.tail_k[..., :n, :].permute(2, 0, 1, 3).contiguous()
            src_v = self.tail_v[..., :n, :].permute(2, 0, 1, 3).contiguous()
            self.host_k[self.host_len:self.host_len + n].copy_(src_k, non_blocking=True)
            self.host_v[self.host_len:self.host_len + n].copy_(src_v, non_blocking=True)
        if side is not None:
            # The tail's storage is read on the side stream; keep the caching
            # allocator from recycling it into compute-stream tensors too early.
            self.tail_k.record_stream(side)
            self.tail_v.record_stream(side)
        cache.stats.d2h_bytes += _nbytes(src_k) + _nbytes(src_v)
        cache.stats.d2h_copies += 2
        self.host_len += n
        self.tail_k = self.tail_k[..., n:, :]
        self.tail_v = self.tail_v[..., n:, :]
        self.keys, self.values = self.tail_k, self.tail_v


# ---------------------------------------------------------------------------
# Split attention: host prefix + HBM tail, merged by log-sum-exp
# ---------------------------------------------------------------------------

_SPLIT_PENDING: dict = {}  # id(tail key tensor) -> (host prefix K, V as [B, H, h, D] views)
_SPLIT_BASE = {"fn": None, "config": None, "prev": None}  # fallback fn; config + impl to restore


def _attn_lse(q, k, v, scale, causal):
    """Explicit-softmax GQA attention that also returns the log-sum-exp.
    q [B, Hq, Q, D]; k, v [B, Hkv, S, D] (any strides). The Q queries are the LAST Q
    positions of the S keys when causal (bottom-right aligned); otherwise they see all S.
    GQA without repeat_kv: the G = Hq/Hkv query heads of a kv head are folded into rows.
    Returns out [B, Hkv, G*Q, D] fp32 and lse [B, Hkv, G*Q] fp32."""
    b, hq, qn, d = q.shape
    hkv, s_len = k.shape[1], k.shape[2]
    g = hq // hkv
    qg = q.reshape(b, hkv, g * qn, d)                    # head h = kv * G + g, so (G, Q) fold is valid
    # Scores are rounded to the KV dtype by the native-dtype matmul (upcasting q/k would copy the
    # host prefix into HBM, defeating zerocopy); max/exp/sum below run in fp32 on those scores.
    # bf16 token mismatches vs hbm are therefore expected; the T3 kernel accumulates scores in fp32.
    s = torch.matmul(qg, k.transpose(-1, -2)).float() * scale   # [B, Hkv, G*Q, S]
    if causal:
        row = torch.arange(g * qn, device=q.device) % qn         # query index within the block
        col = torch.arange(s_len, device=q.device)
        s = s.masked_fill(col[None, :] > (s_len - qn + row)[:, None], float("-inf"))
    lse = torch.logsumexp(s, dim=-1)                     # [B, Hkv, G*Q]
    p = torch.exp(s - lse[..., None]).to(v.dtype)
    return torch.matmul(p, v).float(), lse


def split_attention(q, k_prefix, v_prefix, k_tail, v_tail, scale):
    """Attention of q [B, Hq, Q, D] over [prefix ; tail], where the Q queries are the last
    Q tokens of the tail. Queries see the whole prefix and are causal within the tail.
    Prefix and tail are two separate calls merged by LSE. Returns [B, Q, Hq, D] like HF's
    attention functions. k_prefix may be None (empty prefix)."""
    b, hq, qn, d = q.shape
    o2, l2 = _attn_lse(q, k_tail, v_tail, scale, causal=True)
    if k_prefix is None or k_prefix.shape[2] == 0:
        out = o2
    else:
        o1, l1 = _attn_lse(q, k_prefix, v_prefix, scale, causal=False)
        m = torch.maximum(l1, l2)
        w1, w2 = torch.exp(l1 - m)[..., None], torch.exp(l2 - m)[..., None]
        out = (o1 * w1 + o2 * w2) / (w1 + w2)
    out = out.reshape(b, k_tail.shape[1], hq // k_tail.shape[1], qn, d).reshape(b, hq, qn, d)
    return out.transpose(1, 2).contiguous().to(q.dtype)


def split_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """transformers attention function "kv_split". Layers whose cache registered a host
    prefix (HostOffloadLayer in split mode) take the split path and ignore the mask (the
    causal structure is built in); everything else goes to the original implementation."""
    pending = _SPLIT_PENDING.pop(id(key), None)
    if pending is None:
        return _SPLIT_BASE["fn"](module, query, key, value, attention_mask, dropout=dropout,
                                 scaling=scaling, **kwargs)
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    out = split_attention(query, pending[0], pending[1], key, value, scaling)
    return out, None


def use_split_attention(config):
    """Register "kv_split" and select it on `config` (the target model's). Returns the
    previous implementation name; restore_attention() puts it back (uninstall() does too)."""
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

    prev = config._attn_implementation
    if prev != "kv_split":
        _SPLIT_BASE["fn"] = ALL_ATTENTION_FUNCTIONS.get_interface(prev, eager_attention_forward)
        AttentionInterface.register("kv_split", split_attention_forward)
        AttentionMaskInterface.register("kv_split", ALL_MASK_ATTENTION_FUNCTIONS[prev])
        _SPLIT_BASE["config"], _SPLIT_BASE["prev"] = config, prev
        config._attn_implementation = "kv_split"
    return prev


def restore_attention():
    if _SPLIT_BASE["config"] is not None:
        _SPLIT_BASE["config"]._attn_implementation = _SPLIT_BASE["prev"]
        _SPLIT_BASE["config"] = None


RESIDENT_MODES = ("first", "last", "interleaved", "rotate_fullcopy", "rotate_writeback")
ROTATE_MODES = ("rotate_fullcopy", "rotate_writeback")


def resident_set(num_layers: int, resident_layers: int, mode: str) -> set:
    """Return the indices of the layers, out of `num_layers`, whose history `mode` keeps in
    GPU memory: `resident_layers` of them, clamped to [0, num_layers]. "interleaved" spreads
    them evenly and keeps layer 0, so with R = L/2 the GPU holds layers 0, 2, 4, ... For the
    rotation modes this is the set they start from. Raises ValueError for an unknown mode."""
    if mode not in RESIDENT_MODES:
        raise ValueError(f"resident_mode must be one of {RESIDENT_MODES}, not {mode!r}")
    R = max(0, min(resident_layers, num_layers))
    if mode == "first":
        return set(range(R))
    if mode == "last":
        return set(range(num_layers - R, num_layers))
    return {k * num_layers // R for k in range(R)}


class OffloadedKVCache(Cache):
    """Target-model KV cache with host offload, layer-ahead prefetch through a
    ring of `num_slots` GPU staging buffers, and phase-aware prefetch at the
    verify->draft boundary (DFlash calls crop() exactly at that boundary).
    With a rotation `resident_mode`, the buffers are assigned per layer through
    `slot_of_ordinal` instead of the fixed ring (see the module docstring)."""

    def __init__(
        self,
        config,
        *,
        max_len: int,
        device,
        dtype=torch.bfloat16,
        resident_layers: int = 0,
        num_slots: int = 2,
        phase_prefetch: bool = True,
        tail_keep: int = 64,
        flush_chunk: int = 64,
        prefill_flush_threshold: int = 256,
        stats: OffloadStats | None = None,
        resident_mode: str = "first",
        zerocopy: bool = False,
        split_attn: bool = False,
        prealloc: bool = False,
    ):
        num_layers, kv_heads, head_dim = _kv_geometry(config)
        start = resident_set(num_layers, resident_layers, resident_mode)
        self.resident_mode = resident_mode
        self.rotate = resident_mode in ROTATE_MODES
        self.writeback = resident_mode == "rotate_writeback"
        if self.rotate and zerocopy:
            raise ValueError("rotation needs staged copying: use copy_prefetch, not zerocopy")
        if self.rotate and num_slots < 1:
            raise ValueError("rotation needs at least one spare buffer (num_slots >= 1)")
        self.zerocopy = zerocopy
        # zerocopy only: keep the tail in HBM and attend host prefix + HBM tail separately
        # (needs the "kv_split" attention function, see use_split_attention()).
        self.split_attn = split_attn and zerocopy
        self.prealloc = prealloc  # resident layers use PreallocLayer (no per-step torch.cat)
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.dtype = dtype
        self.max_len = max_len
        self.bsz = 1
        self.kv_heads, self.head_dim = kv_heads, head_dim
        self.stats = stats if stats is not None else OffloadStats()
        self.tail_keep, self.flush_chunk = tail_keep, flush_chunk
        self.prefill_flush_threshold = prefill_flush_threshold
        self.phase_prefetch = phase_prefetch
        self.resident_layers = max(0, min(resident_layers, num_layers))

        if self.is_cuda:
            torch.cuda.synchronize(self.device)  # previous generation is done with the pool
        layers, self.off_layers = [], []
        resident = set() if self.rotate else start
        for i in range(num_layers):
            if i in resident:
                layers.append(PreallocLayer(max_len) if prealloc else DynamicLayer())
            else:
                layer = HostOffloadLayer(self, i, len(self.off_layers))
                self.off_layers.append(layer)
                layers.append(layer)
        super().__init__(layers=layers)

        n_off = len(self.off_layers)
        if self.rotate:
            self.num_slots = min(n_off, self.resident_layers + num_slots)
        else:
            self.num_slots = 0 if zerocopy else (max(1, min(num_slots, n_off)) if n_off else 0)
        shape = (max_len, self.bsz, kv_heads, head_dim)
        self.slot_k = [_pooled(("slot", s, "k", shape, dtype, str(self.device)),
                               lambda: torch.empty(shape, dtype=dtype, device=self.device))
                       for s in range(self.num_slots)]
        self.slot_v = [_pooled(("slot", s, "v", shape, dtype, str(self.device)),
                               lambda: torch.empty(shape, dtype=dtype, device=self.device))
                       for s in range(self.num_slots)]
        self.slot_owner = [(-1, 0)] * self.num_slots  # (offloaded ordinal, valid prefix len)
        self.side = torch.cuda.Stream(self.device) if self.is_cuda else None
        self.events = [None] * n_off
        self.issued = 0            # ordinals [0, issued) have a fetch in flight or done
        self.last_layer_idx = -1   # detects a new forward pass

        # Rotation offloads every layer, so an ordinal is a layer index. `incoming` layers
        # were fetched into a spare buffer and have not run yet; the other owners are held.
        self.slot_of_ordinal, self.incoming, self.free_slots = {}, set(), []
        self.last_run_ordinal = None
        self.slot_writeback_done = [None] * self.num_slots
        self.layer_writeback_done = [None] * n_off
        self.writeback_stream = torch.cuda.Stream(self.device) if (self.is_cuda and self.writeback) else None
        if self.rotate:
            held = sorted(start)
            for s, j in enumerate(held):
                self.slot_of_ordinal[j] = s
                self.slot_owner[s] = (j, 0)
            self.free_slots = list(range(len(held), self.num_slots))

    # -- buffers ------------------------------------------------------------
    def _host_buffers(self, layer_idx):
        shape = (self.max_len, self.bsz, self.kv_heads, self.head_dim)
        pin = self.is_cuda

        if self.zerocopy and self.is_cuda:
            from kvoffload import hostmem  # cudaHostAlloc(mapped) + device pointer, as a CUDA tensor (.cpu_view = host side)

            def alloc():
                return hostmem.host_tensor(shape, self.dtype)
            mode = "zc"
        else:
            def alloc():
                return torch.empty(shape, dtype=self.dtype, pin_memory=pin)
            mode = "pinned"

        return (_pooled(("host", layer_idx, "k", shape, self.dtype, mode), alloc),
                _pooled(("host", layer_idx, "v", shape, self.dtype, mode), alloc))

    def _slot_index(self, ordinal):
        return self.slot_of_ordinal[ordinal] if self.rotate else ordinal % self.num_slots

    def _slot_of(self, ordinal):
        s = self._slot_index(ordinal)
        assert self.slot_owner[s][0] == ordinal, "slot ring out of sync"
        return self.slot_k[s], self.slot_v[s]

    def _truncate_slot_validity(self, ordinal, host_len):
        for s, (owner, valid) in enumerate(self.slot_owner):
            if owner == ordinal and valid > host_len:
                self.slot_owner[s] = (owner, host_len)

    # -- prefetch -------------------------------------------------------------
    def _issue_through(self, k):
        """Start H2D fetches for offloaded ordinals [issued, k). Safe because
        ordinal j reuses the slot of ordinal j - num_slots, whose attention is
        already enqueued on the compute stream when this runs. Under rotation a
        layer that holds a buffer only fetches its new tokens, and a layer that
        needs a buffer waits for a spare one (freed when a fetched layer runs)."""
        k = min(k, len(self.off_layers))
        if self.zerocopy or self.issued >= k:
            return
        if self.is_cuda:
            self.side.wait_stream(torch.cuda.current_stream(self.device))
        while self.issued < k:
            j = self.issued
            if self.rotate and j not in self.slot_of_ordinal and not self.free_slots:
                break
            self._issue(j)
            self.issued += 1

    def _issue(self, j):
        layer = self.off_layers[j]
        if self.rotate and j not in self.slot_of_ordinal:
            s = self.free_slots.pop(0)
            self.slot_of_ordinal[j] = s
            self.incoming.add(j)
            self.stats.swaps += 1
        else:
            s = self._slot_index(j)
        owner, valid = self.slot_owner[s]
        start = valid if owner == j else 0
        end = layer.host_len
        with _stream_ctx(self.side):
            for ev in (self.slot_writeback_done[s], self.layer_writeback_done[j]):
                if ev is not None:
                    self.side.wait_event(ev)
            self.slot_writeback_done[s] = self.layer_writeback_done[j] = None
            if self.is_cuda:
                torch.cuda.nvtx.range_push(f"h2d L{layer.layer_idx}")
            if end > start:
                self.slot_k[s][start:end].copy_(layer.host_k[start:end], non_blocking=True)
                self.slot_v[s][start:end].copy_(layer.host_v[start:end], non_blocking=True)
                self.stats.h2d_bytes += 2 * _nbytes(layer.host_k[start:end])
                self.stats.h2d_copies += 2
            if self.is_cuda:
                ev = torch.cuda.Event()
                ev.record(self.side)
                self.events[j] = ev
                torch.cuda.nvtx.range_pop()
        self.slot_owner[s] = (j, end)

    # -- rotation ---------------------------------------------------------------
    def _held(self):
        """Rotation: number of layers whose history is held in a GPU buffer."""
        return len(self.slot_of_ordinal) - len(self.incoming)

    def _is_held(self, i, j):
        return i is not None and i != j and i in self.slot_of_ordinal and i not in self.incoming

    def _evict(self, j):
        """Rotation: layer j, which has just run, gives up its buffer. The buffer holds
        committed history only; j's tail, with any speculative block, stays on the GPU."""
        s = self.slot_of_ordinal.pop(j)
        n = self.slot_owner[s][1]
        if self.writeback and n > 0:
            layer = self.off_layers[j]
            if self.is_cuda:
                self.writeback_stream.wait_stream(torch.cuda.current_stream(self.device))
            with _stream_ctx(self.writeback_stream):
                layer.host_k[:n].copy_(self.slot_k[s][:n], non_blocking=True)
                layer.host_v[:n].copy_(self.slot_v[s][:n], non_blocking=True)
                if self.is_cuda:
                    ev = torch.cuda.Event()
                    ev.record(self.writeback_stream)
                    self.slot_writeback_done[s] = self.layer_writeback_done[j] = ev
            self.stats.writeback_bytes += 2 * _nbytes(self.slot_k[s][:n])
        self.free_slots.append(s)

    def _rotate_before(self, j):
        """Rotation, just before layer j runs: if j was fetched into a spare buffer, it
        joins the layers held on the GPU, and the layer that ran last (the one needed
        furthest away) gives up its buffer, so the GPU holds R layers between uses."""
        if j in self.incoming:
            self.incoming.discard(j)
            if self._held() > self.resident_layers and self._is_held(self.last_run_ordinal, j):
                self._evict(self.last_run_ordinal)

    def _fetch_now(self, j):
        """Rotation: start the fetch of layer j, which was not fetched ahead, freeing the
        buffer of the layer that ran last if no spare buffer is free. Raises RuntimeError
        if no buffer can be freed."""
        self._issue_through(j + 1)
        if self.issued <= j and self._is_held(self.last_run_ordinal, j):
            self._evict(self.last_run_ordinal)
            self._issue_through(j + 1)
        if self.issued <= j:
            raise RuntimeError(f"rotation: no GPU buffer free for layer {self.off_layers[j].layer_idx}")

    def _release_after_step(self):
        """Rotation, at the verify -> draft boundary: if more than R layers hold a buffer,
        the layer that ran last gives up its buffer."""
        if self._held() > self.resident_layers and self._is_held(self.last_run_ordinal, None):
            self._evict(self.last_run_ordinal)

    # -- Cache API ------------------------------------------------------------
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx <= self.last_layer_idx:  # new forward without a crop() boundary
            self.issued = 0
        self.last_layer_idx = layer_idx
        layer = self.layers[layer_idx]
        if not isinstance(layer, HostOffloadLayer):
            # Resident layer: its compute is free slack to start fetching the
            # first offloaded layers.
            self._issue_through(self.num_slots)
            return layer.update(key_states, value_states, *args, **kwargs)

        j = layer.ordinal
        if self.rotate:
            if self.issued <= j:
                self._fetch_now(j)
            self._rotate_before(j)
        self._issue_through(j + self.num_slots)
        if self.is_cuda and self.events[j] is not None:
            torch.cuda.current_stream(self.device).wait_event(self.events[j])
        keys, values = layer.update(key_states, value_states, *args, **kwargs)
        self.last_run_ordinal = j

        if key_states.shape[-2] > self.prefill_flush_threshold:
            # Prefill: everything is accepted, so push it to host right away
            # instead of holding the whole prompt's KV in HBM until the boundary.
            if self.is_cuda:
                self.side.wait_stream(torch.cuda.current_stream(self.device))
            layer.flush(self.tail_keep, 0)
        return keys, values

    def crop(self, tokens_to_remove: int) -> None:
        # DFlash calls this once per iteration, right after verification:
        # this is the verify -> draft phase boundary.
        super().crop(tokens_to_remove)
        self.stats.boundaries += 1
        if self.is_cuda:
            self.side.wait_stream(torch.cuda.current_stream(self.device))
            torch.cuda.nvtx.range_push("flush")
        for layer in self.off_layers:
            layer.flush(self.tail_keep, self.flush_chunk)
        if self.is_cuda:
            torch.cuda.nvtx.range_pop()
        self.issued = 0
        self.last_layer_idx = -1
        if self.rotate:
            self._release_after_step()
        if self.phase_prefetch:
            # Next verify starts at layer 0; the drafter runs first and never
            # touches the target cache, so fetch the first slots now.
            self._issue_through(self.num_slots)

    # -- reporting ------------------------------------------------------------
    def footprint(self) -> dict:
        """Bytes of target KV in HBM vs host right now (staging slots included).
        Rotation: history held in a GPU buffer counts as GPU-resident, and only the spare
        buffers count as staging. kv_host_bytes counts every layer's history for
        rotate_fullcopy and only the offloaded layers' history for rotate_writeback."""
        if self.rotate:
            return self._rotation_footprint()
        gpu = host = 0
        for layer in self.layers:
            if isinstance(layer, HostOffloadLayer):
                if layer.is_initialized:
                    gpu += _nbytes(layer.tail_k) + _nbytes(layer.tail_v)
                    host += 2 * _nbytes(layer.host_k[: layer.host_len])
            elif layer.is_initialized:
                gpu += _nbytes(layer.keys) + _nbytes(layer.values)
        slots = sum(_nbytes(t) for t in self.slot_k + self.slot_v)
        total = gpu + host
        return {
            "kv_gpu_bytes": gpu,
            "kv_host_bytes": host,
            "staging_slot_bytes": slots,
            "offload_fraction": host / total if total else 0.0,
            "resident_mode": self.resident_mode,
            "zerocopy": self.zerocopy,
            "prealloc": self.prealloc,
        }

    def _rotation_footprint(self) -> dict:
        held = {j for j in self.slot_of_ordinal if j not in self.incoming}
        gpu = offloaded = mirrored = 0
        for layer in self.off_layers:
            if not layer.is_initialized:
                continue
            history = 2 * _nbytes(layer.host_k[: layer.host_len])
            gpu += _nbytes(layer.tail_k) + _nbytes(layer.tail_v)
            if layer.ordinal in held:
                gpu += history
                mirrored += history
            else:
                offloaded += history
        slot_bytes = _nbytes(self.slot_k[0]) + _nbytes(self.slot_v[0]) if self.num_slots else 0
        total = gpu + offloaded
        return {
            "kv_gpu_bytes": gpu,
            "kv_host_bytes": offloaded + (0 if self.writeback else mirrored),
            "staging_slot_bytes": (self.num_slots - len(held)) * slot_bytes,
            "offload_fraction": offloaded / total if total else 0.0,
            "resident_mode": self.resident_mode,
            "zerocopy": self.zerocopy,
            "prealloc": self.prealloc,
        }


# ---------------------------------------------------------------------------
# Factory + DFlash hook
# ---------------------------------------------------------------------------

def make_cache(arm, config, *, device, dtype=torch.bfloat16, max_len=None, stats=None, **knobs):
    arm = canonical(arm)
    stats = stats if stats is not None else OffloadStats()
    if arm == "all_gpu":
        if knobs.get("prealloc"):
            if max_len is None:
                raise ValueError("max_len is required for all_gpu with prealloc")
            num_layers, _, _ = _kv_geometry(config)
            cache = Cache(layers=[PreallocLayer(max_len) for _ in range(num_layers)])
        else:
            cache = DynamicCache(config=config)
    elif arm == "hf_roundtrip_copy":
        cache = _make_hf_offload_cache(config, stats)
    elif arm in ("copy_on_demand", "copy_prefetch", "zerocopy"):
        if max_len is None:
            raise ValueError("max_len is required for offloaded arms")
        if arm == "copy_on_demand":
            knobs = {**knobs, "num_slots": 1, "phase_prefetch": False}
        if arm == "zerocopy":
            knobs = {**knobs, "zerocopy": True, "num_slots": 0, "phase_prefetch": False}
        cache = OffloadedKVCache(config, max_len=max_len, device=device, dtype=dtype, stats=stats, **knobs)
    else:
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    cache.activate_past_recording()
    return cache


class Hook:
    """Holds the most recent target cache so the driver can read its stats."""

    def __init__(self):
        self.stats = OffloadStats()
        self.last_cache = None
        self._orig = None



def install(target, arm, **cache_kwargs) -> Hook:
    """Make dflash_generate build the target's KV cache as `arm`. Idempotent;
    call again to switch arms. Drafter cache is untouched."""
    import dflash.model as dm

    hook = Hook()
    orig = getattr(dm, "_kvoffload_orig_make_cache", None) or dm._make_cache
    dm._kvoffload_orig_make_cache = orig
    target_config = target.config
    if cache_kwargs.get("split_attn") and arm == "zerocopy":
        use_split_attention(target_config)

    def _make_cache(config):
        if config is target_config:
            cache = make_cache(arm, config, device=target.device, dtype=target.dtype,
                               stats=hook.stats, **cache_kwargs)
            hook.last_cache = cache
            return cache
        return orig(config)

    dm._make_cache = _make_cache
    return hook


def uninstall():
    import dflash.model as dm

    orig = getattr(dm, "_kvoffload_orig_make_cache", None)
    if orig is not None:
        dm._make_cache = orig
    restore_attention()
