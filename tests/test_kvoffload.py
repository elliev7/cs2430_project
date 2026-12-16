"""
Correctness test for kvoffload/cache.py. Runs on a laptop CPU in ~20 s (tiny random
models), and on a GPU it also exercises the CUDA streams. Run it FIRST on any
new machine:  python -m tests.test_kvoffload

1. Randomized crop stress test: drive a tiny Qwen3 through prefill + 16-token
   verify blocks with random rollback, and compare logits against the stock
   DynamicCache at every step.
1b. Placements: interleaved resident sets, and rotation's traffic (it keeps R layers
   on the GPU between steps and brings back about L - R layers per step). The
   two test_* functions also run under pytest.
2. End-to-end: run DFlash's real dflash_generate loop with a tiny random
   drafter under every arm; generated token ids must be identical.
"""

import random
import sys

import torch
from transformers import DynamicCache

from kvoffload import cache as ko
from kvoffload.tiny import DEVICE, DTYPE, tiny_drafter, tiny_target

def offload_variants():
    return [
        ("copy_on_demand", dict(arm="copy_on_demand")),
        ("copy_prefetch/2slot", dict(arm="copy_prefetch", num_slots=2)),
        ("copy_prefetch/3slot,R=2", dict(arm="copy_prefetch", num_slots=3, resident_layers=2)),
        ("copy_prefetch/tail0", dict(arm="copy_prefetch", num_slots=2, tail_keep=0, flush_chunk=0)),
        ("copy_prefetch/noPhase", dict(arm="copy_prefetch", num_slots=2, phase_prefetch=False)),
        ("copy_prefetch/R=2,last", dict(arm="copy_prefetch", num_slots=2, resident_layers=2, resident_mode="last")),
        ("zerocopy", dict(arm="zerocopy")),
        ("zerocopy/R=3", dict(arm="zerocopy", resident_layers=3)),
        ("zerocopy/tail0", dict(arm="zerocopy", tail_keep=0, flush_chunk=0)),
        ("zc-split", dict(arm="zerocopy", split_attn=True)),
        ("zc-split/tail0", dict(arm="zerocopy", split_attn=True, tail_keep=0, flush_chunk=0)),
        ("zc-split/tail300", dict(arm="zerocopy", split_attn=True, tail_keep=300)),
        ("zc-split/R=3", dict(arm="zerocopy", split_attn=True, resident_layers=3)),
        ("all_gpu/prealloc", dict(arm="all_gpu", prealloc=True)),
        ("copy_prefetch/R=2,prealloc", dict(arm="copy_prefetch", num_slots=2, resident_layers=2, prealloc=True)),
        ("copy_prefetch/R=6,prealloc", dict(arm="copy_prefetch", num_slots=2, resident_layers=6, prealloc=True)),
        ("zerocopy/R=3,prealloc", dict(arm="zerocopy", resident_layers=3, prealloc=True)),
        ("interleaved/R=3", dict(arm="copy_prefetch", num_slots=2, resident_layers=3, resident_mode="interleaved")),
        ("interleaved/R=2", dict(arm="copy_prefetch", num_slots=2, resident_layers=2, resident_mode="interleaved")),
        ("rotate_fullcopy/R=3", dict(arm="copy_prefetch", num_slots=2, resident_layers=3,
                                     resident_mode="rotate_fullcopy")),
        ("rotate_writeback/R=3", dict(arm="copy_prefetch", num_slots=2, resident_layers=3,
                                      resident_mode="rotate_writeback")),
        ("rotate_writeback/R=2,1slot,tail0", dict(arm="copy_prefetch", num_slots=1, resident_layers=2,
                                                  resident_mode="rotate_writeback", tail_keep=0, flush_chunk=0)),
        ("rotate_fullcopy/R=0", dict(arm="copy_prefetch", num_slots=2, resident_layers=0,
                                     resident_mode="rotate_fullcopy")),
        ("rotate_fullcopy/R=6", dict(arm="copy_prefetch", num_slots=2, resident_layers=6,
                                     resident_mode="rotate_fullcopy")),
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


@torch.inference_mode()
def rotation_traffic(mode, R, num_slots=2, steps=24, prompt_len=300, block=16):
    """Drive a copy_prefetch cache like DFlash with one accepted token per step. Returns
    (layers brought back onto the GPU per step, layers held after each step, write-back
    bytes per step)."""
    model = tiny_target()
    cache = ko.make_cache("copy_prefetch", model.config, device=DEVICE, dtype=DTYPE, max_len=2048,
                          resident_layers=R, num_slots=num_slots, resident_mode=mode)
    ids = torch.randint(0, 128, (1, prompt_len), device=DEVICE)
    model(ids, position_ids=torch.arange(prompt_len, device=DEVICE)[None], past_key_values=cache, use_cache=True)
    cache.crop(0)
    cache.stats.reset()
    start, held = prompt_len, []
    for _ in range(steps):
        blk = torch.randint(0, 128, (1, block), device=DEVICE)
        pos = torch.arange(start, start + block, device=DEVICE)[None]
        model(blk, position_ids=pos, past_key_values=cache, use_cache=True)
        start += 1  # one token accepted, the rest of the block rolled back
        cache.crop(-(cache.get_seq_length() - start))
        held.append(sorted(j for j in cache.slot_of_ordinal if j not in cache.incoming))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return cache.stats.swaps / steps, held, cache.stats.writeback_bytes / steps


def test_resident_sets():
    assert ko.resident_set(36, 18, "interleaved") == set(range(0, 36, 2))
    assert ko.resident_set(36, 27, "interleaved") == set(range(36)) - set(range(3, 36, 4))
    assert ko.resident_set(36, 0, "interleaved") == set()
    assert ko.resident_set(36, 36, "rotate_writeback") == set(range(36))
    assert ko.resident_set(6, 2, "first") == {0, 1}
    assert ko.resident_set(6, 2, "last") == {4, 5}
    try:
        ko.resident_set(6, 2, "middle")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown resident_mode must raise")


def test_rotation_moves_the_offloaded_share():
    L = tiny_target().config.num_hidden_layers
    for mode in ko.ROTATE_MODES:
        per_step, held, wb = rotation_traffic(mode, R=3)
        assert all(len(h) == 3 for h in held), held        # R layers held between steps
        assert len({tuple(h) for h in held}) > 1, held     # and the held set rotates
        assert L - 3 <= per_step <= L - 3 + 1, per_step    # about the offloaded share per step
        assert (wb > 0) == (mode == "rotate_writeback"), wb
    per_step, held, wb = rotation_traffic("rotate_fullcopy", R=0)
    assert all(h == [] for h in held) and L <= per_step <= L + 1, (per_step, held)
    per_step, _, wb = rotation_traffic("interleaved", R=3)
    assert per_step == 0 and wb == 0, (per_step, wb)


def end_to_end(target):
    import dflash.model as dm

    draft = tiny_drafter(target)
    if DEVICE.type != "cuda":
        import time
        dm._cuda_time = time.perf_counter  # DFlash's timer calls torch.cuda.synchronize
    prompt = torch.randint(0, 120, (1, 200), device=DEVICE)
    outs = {}
    variants = [("all_gpu", dict(arm="all_gpu"))] + offload_variants()
    if DEVICE.type == "cuda":
        variants.insert(1, ("hf_roundtrip_copy", dict(arm="hf_roundtrip_copy")))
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
    ok = all(torch.equal(outs["all_gpu"], v) for v in outs.values())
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
    print("[1b] placements: layers brought back per step, and layers held after steps 1-3:")
    for mode, R in (("interleaved", 3), ("rotate_fullcopy", 3), ("rotate_writeback", 3), ("rotate_fullcopy", 0)):
        per_step, held, wb = rotation_traffic(mode, R)
        print(f"  {mode:16s} R={R} swaps/step={per_step:.2f} writeback/step={wb / 1e6:.3f}MB held={held[:3]}")
    try:
        test_resident_sets()
        test_rotation_moves_the_offloaded_share()
        print("  OK  placements")
    except AssertionError as e:
        print("  BAD placements:", e)
        failed = True
    print("[2] dflash_generate end to end (greedy):")
    ok = end_to_end(target)
    print("  outputs identical across arms:", ok)
    failed |= not ok
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
