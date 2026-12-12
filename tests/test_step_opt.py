"""CPU test for step_opt.compile_target: compiled decoder layers give the same logits as eager
through prefill + 16-token verify blocks with rollback, for the stock cache, prealloc, and the
copy-pipeline cache. Needs a C++ compiler for Inductor on CPU. python -m tests.test_step_opt"""
import random
import sys

import torch
from transformers import DynamicCache

from kvoffload import cache as ko
from kvoffload import step_opt
from kvoffload import tiny as tk
from kvoffload import gqa_attn


@torch.inference_mode()
def run(model, make, compiled_model=None, steps=12, prompt_len=200, block=16):
    random.seed(1)
    torch.manual_seed(1)
    cache = make()
    ids = torch.randint(0, 128, (1, prompt_len), device=tk.DEVICE)
    outs = [model(ids, position_ids=torch.arange(prompt_len, device=tk.DEVICE)[None],
                  past_key_values=cache, use_cache=True).logits.clone()]
    cache.crop(0)
    start = prompt_len
    for i in range(steps):
        q = block if i % 3 else 1
        blk = torch.randint(0, 128, (1, q), device=tk.DEVICE)
        outs.append(model(blk, position_ids=torch.arange(start, start + q, device=tk.DEVICE)[None],
                          past_key_values=cache, use_cache=True).logits.clone())
        start += random.randint(1, q)
        cache.crop(-(cache.get_seq_length() - start))
    return outs


def main():
    caches = {
        "dynamic": lambda m: DynamicCache(config=m.config),
        "prealloc": lambda m: ko.make_cache("all_gpu", m.config, device=tk.DEVICE, dtype=tk.DTYPE, max_len=1024, prealloc=True),
        "copy_prefetch/R=2": lambda m: ko.make_cache("copy_prefetch", m.config, device=tk.DEVICE, dtype=tk.DTYPE, max_len=1024, resident_layers=2, num_slots=2),
        "zerocopy": lambda m: ko.make_cache("zerocopy", m.config, device=tk.DEVICE, dtype=tk.DTYPE, max_len=1024),
    }
    bad = False
    for attn in ("sdpa", "dflash_gqa_fold"):
        for name, mk in caches.items():
            eager = tk.tiny_target()
            gqa_attn.use(eager, attn)
            ref = run(eager, lambda: mk(eager))
            comp = tk.tiny_target()
            comp.load_state_dict(eager.state_dict())
            gqa_attn.use(comp, attn)
            step_opt.compile_target(comp)
            got = run(comp, lambda: mk(comp))
            worst = max((a - b).abs().max().item() for a, b in zip(ref, got))
            ok = worst < 1e-4
            bad |= not ok
            print(f"  {'OK ' if ok else 'BAD'} {attn:16s} {name:10s} max|logit diff|={worst:.2e}")
    ko.uninstall()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
