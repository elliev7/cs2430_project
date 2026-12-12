"""
step_opt.py -- cut the CPU launch cost of one target forward (the decode step is launch-bound on GH200).

  compile_target(target, mode)   --compile: torch.compile the cache-free parts of every decoder layer
                                 (input RMSNorm + qkv proj + q/k RMSNorm + rotary; o_proj + residual +
                                 post RMSNorm + MLP + residual). The KV cache update and the attention
                                 call stay eager between the two compiled halves, so every cache arm
                                 (prealloc, offload copy pipeline, zerocopy, split attention) works
                                 unchanged: Dynamo never sees the cache object or the side streams.
                                 dynamic=True: sequence length changes between q_len 1 / 16 / prefill.
  (CUDA graphs: see GraphTarget below.)
Both are off unless the flag is given. Written against transformers 5.15 Qwen3.
"""

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _pre_attn(layer, h, cos, sin):
    """h [B, q, hidden] -> q [B, H, q, D], k/v [B, Hkv, q, D] after norms and rotary."""
    a = layer.self_attn
    x = layer.input_layernorm(h)
    shape = (*x.shape[:-1], -1, a.head_dim)
    q = a.q_norm(a.q_proj(x).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(x).view(shape)).transpose(1, 2)
    v = a.v_proj(x).view(shape).transpose(1, 2)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin, v


def _post_attn(layer, h, attn_flat):
    """h [B, q, hidden] (layer input), attn_flat [B, q, H*D] -> layer output."""
    h = h + layer.self_attn.o_proj(attn_flat)
    return h + layer.mlp(layer.post_attention_layernorm(h))


def _layer_forward(layer, pre, post, hidden_states, attention_mask=None, position_ids=None,
                   past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
    a = layer.self_attn
    cos, sin = position_embeddings
    q, k, v = pre(layer, hidden_states, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, a.layer_idx)
    attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(a.config._attn_implementation, eager_attention_forward)
    out, _ = attn_fn(a, q, k, v, attention_mask, dropout=0.0, scaling=a.scaling,
                     sliding_window=a.sliding_window, **kwargs)
    return post(layer, hidden_states, out.reshape(*hidden_states.shape[:-1], -1).contiguous())


def compile_target(target, mode="default"):
    """Patch every decoder layer's forward in place. One compiled function pair is shared by all
    layers (Dynamo treats the layer's parameters as inputs), so compile cost is paid once."""
    kw = dict(dynamic=True, fullgraph=True)
    if mode != "default":
        kw["mode"] = mode
    pre = torch.compile(_pre_attn, **kw)
    post = torch.compile(_post_attn, **kw)
    for layer in target.model.layers:
        layer.forward = (lambda l: lambda *a, **k: _layer_forward(l, pre, post, *a, **k))(layer)
    return pre, post


# ---------------------------------------------------------------------------
# CUDA graphs
# ---------------------------------------------------------------------------

class GraphTarget:
    """--cuda-graph: replay the whole target forward as one CUDA graph per (q_len, KV-length bucket).

    How the dynamic KV length is handled: one graph per bucket of `bucket` tokens (default 256).
    Inside a graph the KV buffers are the fixed [B, H, max_len, D] preallocated ones (PreallocLayer,
    or the mapped host buffer for zerocopy), new tokens are written with index_copy_ at a device
    tensor `start + arange(q)`, and attention runs over the first L rows (L = bucket ceiling) with
    a mask built on the device from `start`, so rows past the real length contribute exactly 0.
    Needs --attn dflash_gqa_fold (the only attention function with a padded-mask path) and
    --prealloc. Supported arms: all_gpu, copy_prefetch with all layers resident (e.g. copy_prefetch:36), zerocopy
    (no split attention). NOT supported: copy_prefetch/copy_on_demand with offloaded layers (the H2D copies are
    sized by a Python host_len that changes every step, and the side-stream pipeline is not captured).

    Python state that replay skips is advanced by hand (`advance`) after each replay. The first call of
    a generation (prefill, n == 0) and odd q_len (tail of a generation) run eagerly. The caches are
    reused across generations (`attach` wraps dflash's cache factory) because graphs hold buffer
    addresses; graphs are captured lazily, so run one untimed generation first.
    """

    def __init__(self, target, bucket=256):
        from kvoffload import cache as ko
        self.ko, self.target, self.bucket = ko, target, bucket
        if target.config._attn_implementation != "verify_gqa_fold":
            raise SystemExit("--cuda-graph needs --attn dflash_gqa_fold")
        self.orig_forward = target.forward
        target.forward = self
        c = target.config
        self.n_rep = c.num_attention_heads // c.num_key_value_heads
        self.cache = None
        self.graphs = {}   # (q, L, hidden_states) -> (graph, output)
        self.inputs = {}   # q -> (input_ids, position_ids, start) static buffers
        self.pool = None
        self.replays = 0
        self.eager_decode = 0  # decode-step calls (n > 0) that fell back to eager

    def attach(self, block_sizes, all_sizes=False):
        """Call after ko.install(...) for each arm: wrap its cache factory so the cache (and its
        buffer addresses) survives from one dflash_generate to the next."""
        import dflash.model as dm
        inner = dm._make_cache
        target_config = self.target.config
        self.sizes = set(range(1, max(block_sizes) + 1)) if all_sizes else {1, *block_sizes}
        self.cache, self.graphs, self.pool = None, {}, None

        def make(config):
            if config is not target_config:
                return inner(config)
            if self.cache is None:
                self.cache = inner(config)
                self._check(self.cache)
            else:
                self._reset(self.cache)
            return self.cache

        dm._make_cache = make

    @torch.inference_mode()
    def _check(self, cache):
        if any(isinstance(l, self.ko.HostOffloadLayer) for l in cache.layers) and not getattr(cache, "zerocopy", False):
            raise SystemExit("--cuda-graph: the copy pipeline (copy_prefetch/copy_on_demand with offloaded layers) is not supported; "
                             "use all_gpu, copy_prefetch:36 or zerocopy")
        for l in cache.layers:  # padded rows are attended with weight 0: they must not hold NaN garbage
            if isinstance(l, self.ko.HostOffloadLayer):
                getattr(l.host_k, "cpu_view", l.host_k).zero_()
                getattr(l.host_v, "cpu_view", l.host_v).zero_()
        l0 = cache.layers[0]
        self.max_len = l0.max_len if isinstance(l0, self.ko.PreallocLayer) else l0.host_k.shape[0]
        if getattr(cache, "split_attn", False):
            raise SystemExit("--cuda-graph does not support split attention")
        if not all(isinstance(l, (self.ko.PreallocLayer, self.ko.HostOffloadLayer)) for l in cache.layers):
            raise SystemExit("--cuda-graph needs --prealloc")

    def _reset(self, cache):
        for l in cache.layers:
            if isinstance(l, self.ko.PreallocLayer):
                l.reset()
            else:  # zerocopy HostOffloadLayer: host buffers are pooled (fixed addresses); drop state
                l.host_len = 0
                l.tail_on_host = 0
                if l.is_initialized:
                    l.tail_k, l.tail_v = l.tail_k[..., :0, :], l.tail_v[..., :0, :]
                    l.keys, l.values = l.tail_k, l.tail_v
        if hasattr(cache, "issued"):
            cache.issued, cache.last_layer_idx = 0, -1

    def _ready(self, cache, t):
        n = cache.get_seq_length()
        if n == 0 or t not in self.sizes:
            return False
        return n + t <= self.max_len

    def _normalize(self, cache):
        """zerocopy: graph steps keep no HBM tail; push any (prefill) tail to the host buffer first."""
        for l in getattr(cache, "off_layers", []):
            if l.is_initialized and l.tail_k.shape[-2] > 0:
                l.flush(0, 0)

    def _capture(self, key, cache, output_hidden_states):
        ko = self.ko
        q, L, _ = key
        dev = self.target.device
        if q not in self.inputs:
            self.inputs[q] = (torch.zeros(1, q, dtype=torch.long, device=dev),
                              torch.zeros(1, q, dtype=torch.long, device=dev),
                              torch.zeros(1, dtype=torch.long, device=dev),
                              torch.arange(q, device=dev))
        ids, pos, start, ar_q = self.inputs[q]
        start.fill_(cache.get_seq_length())  # warmup writes rows [n, n + q) of every layer: harmless, rewritten later
        ar_L = torch.arange(L, device=dev)

        def step():
            idx = start + ar_q                                    # [q] absolute positions of the new tokens
            vis = ar_L[None, :] <= idx[:, None]                   # [q, L] bottom-right causal over padded rows
            mask = vis[None].expand(self.n_rep, q, L).reshape(1, 1, self.n_rep * q, L)  # fold: row = r * q + i
            ko.STATIC = ko.StaticStep(idx, L, mask)
            try:
                return self.orig_forward(ids, position_ids=pos, past_key_values=cache, use_cache=True,
                                         output_hidden_states=output_hidden_states)
            finally:
                ko.STATIC = None

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):  # warmup (also triggers --compile); writes only rows >= n, rewritten later
                step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = step()
        self.graphs[key] = (g, out, ar_L)  # ar_L: the graph reads it, so it must outlive this call

    def __call__(self, input_ids, position_ids=None, past_key_values=None, use_cache=True,
                 output_hidden_states=False, **kwargs):
        cache, t = past_key_values, input_ids.shape[1]
        if cache is not None and cache is self.cache and cache.get_seq_length() > 0 and not self._ready(cache, t):
            self.eager_decode += 1
        if cache is None or kwargs or position_ids is None or cache is not self.cache or not self._ready(cache, t):
            return self.orig_forward(input_ids, position_ids=position_ids, past_key_values=cache,
                                     use_cache=use_cache, output_hidden_states=output_hidden_states, **kwargs)
        self._normalize(cache)
        n = cache.get_seq_length()
        L = min(-(-(n + t) // self.bucket) * self.bucket, self.max_len)
        key = (t, L, bool(output_hidden_states))
        if key not in self.graphs:
            self._capture(key, cache, bool(output_hidden_states))
        g, out, _ = self.graphs[key]
        ids, pos, start, _ = self.inputs[t]
        ids.copy_(input_ids)
        pos.copy_(position_ids)
        start.fill_(n)
        g.replay()
        self.replays += 1
        for l in cache.layers:
            l.advance(t)
        if getattr(cache, "zerocopy", False):  # same accounting as the eager zerocopy path
            for l in cache.off_layers:
                nb = 2 * self.ko._nbytes(l.host_k[:l.host_len])
                cache.stats.zc_read_bytes += nb
                cache.stats.h2d_bytes += nb
        return out
