"""
gqa_attn.py -- attention functions for the verify block that avoid transformers'
`repeat_kv` materialization (4x K/V copy per layer per step for Qwen3-8B, 32:8 heads).

Two variants (CLI names; registered as verify_gqa / verify_gqa_fold, see REGISTERED):
  dflash_gqa       SDPA with enable_gqa=True. q_len == kv_len: is_causal=True (prefill).
                   1 < q_len < kv_len: bool bottom-right causal mask, same visibility rule as
                   dflash.model._attention_mask (query i sees keys <= kv_len - q_len + i).
  dflash_gqa_fold  Same math, no enable_gqa: the n_rep query heads that share a KV head are
                   folded into the query-length axis ([B, Hkv, n_rep * q, D]), so K/V are
                   read once, unexpanded, by plain MHA SDPA. Use it if the profile shows that
                   enable_gqa + mask falls to the math kernel on the GPU (it may).
q_len == 1 delegates to transformers' stock sdpa_attention_forward, unchanged.

No mask function is registered for these names, so transformers builds no attention_mask
(it passes None); the mask is built here. Valid for batch size 1 / no padding, which is
all the DFlash loop does. Select with `use(model, name)`.
"""

import torch
import kvoffload
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

NAMES = ("dflash_gqa", "dflash_gqa_fold")  # CLI names
# transformers treats any attn name containing "flash" as flash-attention and tries to import it, so the
# names registered with AttentionInterface avoid that substring.
REGISTERED = {"dflash_gqa": "verify_gqa", "dflash_gqa_fold": "verify_gqa_fold"}


def _bottom_right_causal(q_len, kv_len, device):
    # [1, 1, q_len, kv_len] bool, True = visible
    qpos = kv_len - q_len + torch.arange(q_len, device=device)[:, None]
    return (torch.arange(kv_len, device=device)[None, :] <= qpos)[None, None]


def _sdpa(q, k, v, mask, scaling, causal, **kw):
    return torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, scale=scaling, is_causal=causal, **kw)


def dflash_gqa_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                         is_causal=None, **kwargs):
    # query [B, H, q, D]; key/value [B, Hkv, kv, D] (any strides)
    q_len, kv_len = query.shape[2], key.shape[2]
    if q_len == 1 or getattr(module, "num_key_value_groups", 1) == 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kwargs)
    if q_len == kv_len:
        out = _sdpa(query, key, value, None, scaling, True, enable_gqa=True)
    else:
        out = _sdpa(query, key, value, _bottom_right_causal(q_len, kv_len, query.device),
                    scaling, False, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None  # [B, q, H, D]


def dflash_gqa_fold_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                              is_causal=None, **kwargs):
    q_len, kv_len = query.shape[2], key.shape[2]
    n_rep = getattr(module, "num_key_value_groups", 1)
    if kvoffload.STATIC is not None:  # CUDA-graph step: padded K/V, mask from the device-side position
        b, h, _, d = query.shape
        qf = query.reshape(b, h // n_rep, n_rep * q_len, d)
        if q_len == 1 and module.layer_idx not in kvoffload.STATIC.host_layers:
            # Masked SDPA over folded rows has only Hkv (=8) CTAs at q_len 1 and no split-K, which was 1.7x slower than the
            # stock decode kernel on the A40. Two batched matmuls read K and V once, unexpanded, and parallelize over KV. (Not used for host-mapped
            # layers: the strided gemv read was 1.7x slower from mapped host memory on the A40 than the folded SDPA.)
            s = torch.matmul(qf, key.transpose(-1, -2)) * scaling              # [B, Hkv, n_rep, L]
            p = torch.softmax(s.masked_fill(~kvoffload.STATIC.mask, float("-inf")), dim=-1, dtype=torch.float32)
            out = torch.matmul(p.to(query.dtype), value)                        # [B, Hkv, n_rep, D]
        else:
            out = _sdpa(qf, key, value, kvoffload.STATIC.mask, scaling, False)
        return out.reshape(b, h, q_len, d).transpose(1, 2).contiguous(), None
    if q_len == 1 or n_rep == 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, is_causal=is_causal, **kwargs)
    if q_len == kv_len:  # prefill: no folded mask (it would be n_rep*q x kv); flash path as in dflash_gqa
        out = _sdpa(query, key, value, None, scaling, True, enable_gqa=True)
        return out.transpose(1, 2).contiguous(), None
    b, h, _, d = query.shape
    hkv = h // n_rep
    # head h = kv * n_rep + r (same order as repeat_kv); fold r into the query axis: row = r * q + i
    qf = query.reshape(b, hkv, n_rep * q_len, d)
    mask = _bottom_right_causal(q_len, kv_len, query.device)
    mask = mask.expand(1, n_rep, q_len, kv_len).reshape(1, 1, n_rep * q_len, kv_len)
    out = _sdpa(qf, key, value, mask, scaling, False)  # [B, Hkv, n_rep * q, D]
    out = out.reshape(b, h, q_len, d)
    return out.transpose(1, 2).contiguous(), None


_registered = False


def register():
    global _registered
    if not _registered:
        AttentionInterface.register(REGISTERED["dflash_gqa"], dflash_gqa_attention)
        AttentionInterface.register(REGISTERED["dflash_gqa_fold"], dflash_gqa_fold_attention)
        _registered = True


def use(model, name):
    """Switch `model` (the target only; never the drafter) to attention function `name`."""
    if name == "sdpa":
        return
    register()
    model.set_attn_implementation(REGISTERED[name])
