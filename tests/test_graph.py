"""GPU test for step_opt.GraphTarget (CUDA graphs): tiny Qwen3, prefill + q_len 1/16 steps with random
rollback, logits replayed from graphs vs the same model run eagerly, for all_gpu/prealloc, copy_prefetch with all
layers resident, zerocopy; with and without --compile; two generations on one reused cache; 64-token
buckets so several graphs are captured. Skips (exit 0, says so) without CUDA.   python -m tests.test_graph"""
import sys

import torch

from kvoffload import gqa_attn
from kvoffload import cache as ko
from kvoffload import step_opt
from kvoffload import tiny as tk
from tests.test_step_opt import run


def main():
    if not torch.cuda.is_available():
        print("no CUDA: test_graph.py SKIPPED (not tested)")
        return
    dev, dt = tk.DEVICE, tk.DTYPE
    mk = {
        "all_gpu/prealloc": lambda m: ko.make_cache("all_gpu", m.config, device=dev, dtype=dt, max_len=1024, prealloc=True),
        "copy_prefetch/R=6": lambda m: ko.make_cache("copy_prefetch", m.config, device=dev, dtype=dt, max_len=1024, resident_layers=6, prealloc=True),
        "zerocopy/R=0": lambda m: ko.make_cache("zerocopy", m.config, device=dev, dtype=dt, max_len=1024, tail_keep=0, flush_chunk=0),
    }
    bad = False
    for compiled in (False, True):
        for name, make in mk.items():
            eager = tk.tiny_target()
            gqa_attn.use(eager, "dflash_gqa_fold")
            ref = run(eager, lambda: make(eager))
            m = tk.tiny_target()
            m.load_state_dict(eager.state_dict())
            gqa_attn.use(m, "dflash_gqa_fold")
            if compiled:
                step_opt.compile_target(m)
            gt = step_opt.GraphTarget(m, bucket=64)
            gt.sizes = {1, 16}
            cache = make(m)
            gt._check(cache)
            gt.cache = cache
            worst = 0.0
            for gen in range(2):
                gt._reset(cache)
                got = run(m, lambda: cache)
                worst = max(worst, max((a - b).abs().max().item() for a, b in zip(ref, got)))
            ok = worst < 1e-4 and gt.replays > 0
            bad |= not ok
            print(f"  {'OK ' if ok else 'BAD'} compile={compiled!s:5s} {name:13s} graphs={len(gt.graphs)} "
                  f"replays={gt.replays} max|logit diff|={worst:.2e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
