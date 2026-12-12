"""
CPU equivalence test for gqa_attn.py: dflash_gqa / dflash_gqa_fold vs stock sdpa (repeat_kv + mask).
GQA 32:8 heads, D=128, fp32, tolerance 1e-3 (max abs diff reported), for q_len 1, 16 (verify block on
a 300-token prefix and with non-contiguous [S,B,H,D]-style K/V views) and a prefill-size chunk (both variants)
(q_len == kv_len). Also checks the mask against dflash.model._attention_mask, and end to end that a
tiny Qwen3 gives the same logits with each attention name. Run: python -m tests.test_gqa_attn
"""
import sys
import types

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from kvoffload import gqa_attn

torch.manual_seed(0)
H, HKV, D, TOL = 32, 8, 128, 1e-3


def stock(module, q, k, v):
    # what transformers hands the stock path: bool bottom-right causal mask when q_len > 1, None at q_len 1
    q_len, kv_len = q.shape[2], k.shape[2]
    mask = None if q_len == 1 else gqa_attn._bottom_right_causal(q_len, kv_len, q.device)
    return sdpa_attention_forward(module, q, k, v, mask, scaling=D ** -0.5)[0]


def main():
    module = types.SimpleNamespace(num_key_value_groups=H // HKV, is_causal=True)
    failed = False
    print(f"[1] attention outputs vs stock sdpa (GQA {H}:{HKV}, D={D}, fp32, tol {TOL}):")
    for q_len, kv_len, strided in [(1, 300, False), (16, 300, False), (16, 300, True), (16, 16, False),
                                   (1, 1, False), (7, 40, False), (512, 512, False)]:
        q = torch.randn(1, H, q_len, D)
        if strided:  # like the offloaded caches: view of a [S, B, H, D] buffer permuted to [B, H, S, D]
            k = torch.randn(kv_len + 8, 1, HKV, D)[:kv_len].permute(1, 2, 0, 3)
            v = torch.randn(kv_len + 8, 1, HKV, D)[:kv_len].permute(1, 2, 0, 3)
        else:
            k, v = torch.randn(1, HKV, kv_len, D), torch.randn(1, HKV, kv_len, D)
        ref = stock(module, q, k, v)
        for name, fn in [("dflash_gqa", gqa_attn.dflash_gqa_attention),
                         ("dflash_gqa_fold", gqa_attn.dflash_gqa_fold_attention)]:
            out = fn(module, q, k, v, None, scaling=D ** -0.5)[0]
            assert out.shape == ref.shape == (1, q_len, H, D), (out.shape, ref.shape)
            diff = (out - ref).abs().max().item()
            ok = diff < TOL
            failed |= not ok
            print(f"  {'OK ' if ok else 'BAD'} {name:16s} q={q_len:4d} kv={kv_len:4d} strided={strided!s:5s} maxdiff={diff:.2e}")

    print("[2] mask equals dflash.model._attention_mask (causal):")
    import dflash.model as dm
    for q_len, kv_len in [(16, 300), (16, 16), (1, 50), (5, 9)]:
        a = gqa_attn._bottom_right_causal(q_len, kv_len, torch.device("cpu"))
        b = dm._attention_mask(torch.empty(1, 1, q_len, 1), torch.empty(1, 1, kv_len, 1),
                               is_causal=True, sliding_window=None)
        ok = torch.equal(a, b)
        failed |= not ok
        print(f"  {'OK ' if ok else 'BAD'} q={q_len} kv={kv_len}")

    print("[3] tiny Qwen3 end to end, prefill + verify blocks with cache (max |logit diff| vs sdpa):")
    from kvoffload import tiny as tk
    from transformers import DynamicCache
    model = tk.tiny_target()
    ids = torch.randint(0, 128, (1, 100))
    blk = torch.randint(0, 128, (1, 16))
    def run(name):
        gqa_attn.use(model, name)
        cache = DynamicCache(config=model.config)
        a = model(ids, position_ids=torch.arange(100)[None], past_key_values=cache, use_cache=True).logits
        b = model(blk, position_ids=torch.arange(100, 116)[None], past_key_values=cache, use_cache=True).logits
        c = model(blk[:, :1], position_ids=torch.arange(116, 117)[None], past_key_values=cache, use_cache=True).logits
        return a, b, c
    with torch.inference_mode():
        ref = run("sdpa")
        for name in gqa_attn.NAMES:
            worst = max((x - y).abs().max().item() for x, y in zip(ref, run(name)))
            ok = worst < 1e-4
            failed |= not ok
            print(f"  {'OK ' if ok else 'BAD'} {name:16s} diff={worst:.2e}")
        gqa_attn.use(model, "sdpa")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
