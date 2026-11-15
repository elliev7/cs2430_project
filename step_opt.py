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
