"""
Correctness test for kvoffload.py. Runs on a laptop CPU in ~20 s (tiny random
models), and on a GPU it also exercises the CUDA streams. Run it FIRST on any
new machine:  python test_kvoffload.py

1. Randomized crop stress test: drive a tiny Qwen3 through prefill + 16-token
   verify blocks with random rollback, and compare logits against the stock
   DynamicCache at every step.
2. End-to-end: run DFlash's real dflash_generate loop with a tiny random
   drafter under every arm; generated token ids must be identical.
"""

import random
import sys

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

import kvoffload as ko

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32  # exact comparisons are easier in fp32
torch.manual_seed(0)
random.seed(0)


def tiny_target():
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=4096, tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).to(DEVICE, DTYPE).eval()


def offload_variants():
    return [
        ("ondemand", dict(arm="ondemand")),
        ("ours/2slot", dict(arm="ours", num_slots=2)),
        ("ours/3slot,R=2", dict(arm="ours", num_slots=3, resident_layers=2)),
        ("ours/tail0", dict(arm="ours", num_slots=2, tail_keep=0, flush_chunk=0)),
        ("ours/noPhase", dict(arm="ours", num_slots=2, phase_prefetch=False)),
        ("ours/R=2,last", dict(arm="ours", num_slots=2, resident_layers=2, resident_mode="last")),
        ("zerocopy", dict(arm="zerocopy")),
        ("zerocopy/R=3", dict(arm="zerocopy", resident_layers=3)),
        ("zerocopy/tail0", dict(arm="zerocopy", tail_keep=0, flush_chunk=0)),
        ("zc-split", dict(arm="zerocopy", split_attn=True)),
        ("zc-split/tail0", dict(arm="zerocopy", split_attn=True, tail_keep=0, flush_chunk=0)),
        ("zc-split/tail300", dict(arm="zerocopy", split_attn=True, tail_keep=300)),
        ("zc-split/R=3", dict(arm="zerocopy", split_attn=True, resident_layers=3)),
        ("hbm/prealloc", dict(arm="hbm", prealloc=True)),
        ("ours/R=2,prealloc", dict(arm="ours", num_slots=2, resident_layers=2, prealloc=True)),
        ("ours/R=6,prealloc", dict(arm="ours", num_slots=2, resident_layers=6, prealloc=True)),
        ("zerocopy/R=3,prealloc", dict(arm="zerocopy", resident_layers=3, prealloc=True)),
    ]


@torch.inference_mode()
def crop_stress(model, variant_kwargs, steps=40, prompt_len=300, block=16):
    kw = dict(variant_kwargs)
    arm = kw.pop("arm")
    if kw.get("split_attn"):
        ko.use_split_attention(model.config)
    ref = DynamicCache(config=model.config)
    test = ko.make_cache(arm, model.config, device=DEVICE, dtype=DTYPE, max_len=2048, **kw)
    ids = torch.randint(0, 128, (1, prompt_len), device=DEVICE)
    pos = torch.arange(prompt_len, device=DEVICE)[None]
    a = model(ids, position_ids=pos, past_key_values=ref, use_cache=True).logits
    b = model(ids, position_ids=pos, past_key_values=test, use_cache=True).logits
    worst = (a - b).abs().max().item()
    ref.crop(0)
    test.crop(0)
    start = prompt_len
    for _ in range(steps):
        blk = torch.randint(0, 128, (1, block), device=DEVICE)
        bpos = torch.arange(start, start + block, device=DEVICE)[None]
        a = model(blk, position_ids=bpos, past_key_values=ref, use_cache=True).logits
        b = model(blk, position_ids=bpos, past_key_values=test, use_cache=True).logits
        worst = max(worst, (a - b).abs().max().item())
        produced = random.randint(1, block)
        start += produced
        for c in (ref, test):
            c.crop(-(c.get_seq_length() - start))
        assert ref.get_seq_length() == test.get_seq_length() == start
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ko.restore_attention()
    return worst, test


def tiny_drafter(target):
    import dflash.model as dm

    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=4096,
    )
    cfg.num_target_layers = target.config.num_hidden_layers
    cfg.block_size = 16
    cfg.mask_token_id = 127
    cfg._attn_implementation = "sdpa"
    return dm.DFlashDraftModel(cfg).to(DEVICE, DTYPE).eval()


def end_to_end(target):
    import dflash.model as dm

    draft = tiny_drafter(target)
    if DEVICE.type != "cuda":
        import time
        dm._cuda_time = time.perf_counter  # DFlash's timer calls torch.cuda.synchronize
    prompt = torch.randint(0, 120, (1, 200), device=DEVICE)
    outs = {}
    variants = [("hbm", dict(arm="hbm"))] + offload_variants()
    if DEVICE.type == "cuda":
        variants.insert(1, ("hf_offload", dict(arm="hf_offload")))
    for name, kw in variants:
        kw = dict(kw)
        arm = kw.pop("arm")
        if arm == "zerocopy":
            kw.setdefault("prefill_flush_threshold", 128)  # 200-token prompt takes the 2a prefill path
        hook = ko.install(target, arm, max_len=2048, **kw)
        res = dm.dflash_generate(draft, target, prompt, max_new_tokens=300,
                                 stop_token_ids=None, temperature=0.0, return_stats=True)
        outs[name] = res.output_ids
        acc = sum(res.acceptance_lengths) / len(res.acceptance_lengths)
        print(f"  {name:16s} tokens={res.num_output_tokens:4d} mean_accept={acc:.2f} "
              f"h2d={hook.stats.h2d_bytes / 1e6:7.2f}MB d2h={hook.stats.d2h_bytes / 1e6:6.2f}MB "
              f"suppressed={hook.stats.suppressed_bytes / 1e6:5.2f}MB")
    ko.uninstall()
    ok = all(torch.equal(outs["hbm"], v) for v in outs.values())
    return ok


def main():
    print(f"device={DEVICE}")
    target = tiny_target()
    failed = False
    print("[1] randomized crop stress vs DynamicCache (max |logit diff|):")
    for name, kw in offload_variants():
        worst, cache = crop_stress(target, kw)
        fp = cache.footprint() if hasattr(cache, "footprint") else {"offload_fraction": 0.0}
        flag = "OK " if worst < 1e-4 else "BAD"
        failed |= flag == "BAD"
        print(f"  {flag} {name:16s} diff={worst:.2e} offload_fraction={fp['offload_fraction']:.2f}")
    print("[2] dflash_generate end to end (greedy):")
    ok = end_to_end(target)
    print("  outputs identical across arms:", ok)
    failed |= not ok
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
