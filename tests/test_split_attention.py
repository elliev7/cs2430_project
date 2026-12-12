"""
CPU tests for zero-copy split attention (kvoffload.split_attention) and zero-copy prefill.

1. split_attention (host prefix + HBM tail, LSE merge) == one full attention over
   [prefix ; tail] with queries = last Q tokens, causal within the tail. GQA 32:8, fp32,
   several prefix/tail splits and q_len in {1, 16, whole tail}. Tolerance 1e-4.
2. Zero-copy prefill: prefill reads nothing from the host buffer (zc_read_bytes == 0) and
   writes the prefix once per offloaded layer (d2h_bytes == (prompt - tail_keep) tokens).
"""
import sys

import torch
import torch.nn.functional as F

from kvoffload import cache as ko
from kvoffload.tiny import DEVICE, DTYPE, tiny_target

torch.manual_seed(1)


def full_reference(q, k, v, scale):
    """q [B,Hq,Q,D]; k,v [B,Hkv,S,D]; queries are the last Q positions. -> [B,Q,Hq,D]"""
    b, hq, qn, d = q.shape
    s_len = k.shape[2]
    rep = hq // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    mask = torch.arange(s_len)[None, :] <= (s_len - qn + torch.arange(qn))[:, None]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale).transpose(1, 2)


def test_math():
    hq, hkv, d = 32, 8, 32
    worst = 0.0
    for qn, prefix, tail in [(1, 0, 1), (1, 100, 1), (1, 100, 70), (16, 0, 16), (16, 1, 16), (16, 500, 16),
                             (16, 500, 80), (16, 37, 200), (200, 300, 200), (64, 0, 64), (16, 2000, 2048)]:
        q = torch.randn(1, hq, qn, d, dtype=DTYPE)
        k = torch.randn(1, hkv, prefix + tail, d, dtype=DTYPE) * 2
        v = torch.randn(1, hkv, prefix + tail, d, dtype=DTYPE)
        scale = d ** -0.5
        ref = full_reference(q, k, v, scale)
        # prefix comes from a [S,B,H,D] buffer, as in the host layout
        host_k = k[:, :, :prefix].permute(2, 0, 1, 3).contiguous()
        host_v = v[:, :, :prefix].permute(2, 0, 1, 3).contiguous()
        out = ko.split_attention(q, host_k.permute(1, 2, 0, 3), host_v.permute(1, 2, 0, 3),
                                 k[:, :, prefix:], v[:, :, prefix:], scale)
        diff = (out - ref).abs().max().item()
        worst = max(worst, diff)
        assert diff < 1e-4, (qn, prefix, tail, diff)
    print(f"  split attention vs full: max abs diff {worst:.2e} (tol 1e-4)")


@torch.inference_mode()
def test_prefill():
    model = tiny_target()
    prompt, keep = 300, 64
    ids = torch.randint(0, 128, (1, prompt), device=DEVICE)
    pos = torch.arange(prompt, device=DEVICE)[None]
    for split in (False, True):
        if split:
            ko.use_split_attention(model.config)
        cache = ko.make_cache("zerocopy", model.config, device=DEVICE, dtype=DTYPE, max_len=1024,
                              tail_keep=keep, split_attn=split)
        model(ids, position_ids=pos, past_key_values=cache, use_cache=True)
        n_off = len(cache.off_layers)
        per_tok = 2 * cache.kv_heads * cache.head_dim * 4
        st = cache.stats
        assert st.zc_read_bytes == 0 and st.h2d_bytes == 0, st
        assert st.d2h_bytes == n_off * (prompt - keep) * per_tok, (st.d2h_bytes, n_off * (prompt - keep) * per_tok)
        assert all(l.host_len == prompt - keep for l in cache.off_layers)
        ko.restore_attention()
    print(f"  prefill: zero host reads, one D2H write of the prefix per layer ({n_off} layers)")


if __name__ == "__main__":
    print("[split] LSE-merged attention and zero-copy prefill")
    test_math()
    test_prefill()
    print("  OK")
