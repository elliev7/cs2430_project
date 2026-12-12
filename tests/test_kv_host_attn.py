"""
test_kv_host_attn.py -- reference tests (always) + Triton kernel tests (when triton is importable).
  python -m tests.test_kv_host_attn                          # CPU: reference vs SDPA; kernel skipped if no triton
  TRITON_INTERPRET=1 python -m tests.test_kv_host_attn       # Linux: kernel under the Triton interpreter, CPU tensors
  python -m tests.test_kv_host_attn                          # GPU box: kernel on real hardware (bf16 and fp16)
The kernel tests have NOT been run by the author (no triton on the dev machine).
"""

import torch

from kvoffload.kv_host_attn_ref import kv_host_attn_ref, merge_lse, partial_attn, rows_view, sdpa_ref

HQ, HKV, D = 32, 8, 128


def mk(S, Q, dtype, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g).to(dtype).to(device)
    return r(1, HQ, Q, D), r(S, 1, HKV, D), r(S, 1, HKV, D)


def test_reference():
    worst = 0.0
    for S, Q, nsplit, tile in [(300, 16, 1, 64), (300, 16, 4, 64), (1000, 16, 7, 32), (130, 5, 3, 64), (200, 1, 2, 64),
                               (16, 16, 2, 8), (64, 16, 3, 64)]:  # last two: block-only keys, empty trailing splits
        q, k, v = mk(S, Q, torch.float32, "cpu")
        d = (kv_host_attn_ref(q, k, v, nsplit, tile) - sdpa_ref(q, k, v)).abs().max().item()
        worst = max(worst, d)
        assert d < 1e-4, (S, Q, nsplit, tile, d)
    print(f"reference vs SDPA (fp32, causal 16-block over prefix+block, split-K LSE merge): max abs diff {worst:.2e}")


def test_merge_matches_full_softmax():
    # LSE merge of arbitrary uneven splits == one softmax; includes a split where some rows see nothing
    q, k, v = mk(97, 16, torch.float32, "cpu", seed=1)
    qr, G, S, Q = rows_view(q, HKV), HQ // HKV, 97, 16
    sc = D ** -0.5
    cuts = [0, 3, 50, 97]
    parts = [partial_attn(qr, k, v, a, b, S, Q, G, sc, 16) for a, b in zip(cuts, cuts[1:])]
    full = partial_attn(qr, k, v, 0, S, S, Q, G, sc, 16)[0]
    d = (merge_lse(torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts])) - full).abs().max().item()
    assert d < 1e-5, d
    print(f"uneven split merge vs unsplit: max abs diff {d:.2e}")


def test_kernel():
    try:
        import triton  # noqa: F401
        from kvoffload.kv_host_attn import kv_host_attn
    except ImportError as e:
        if torch.cuda.is_available():
            raise AssertionError(f"GPU present but triton not importable: {e}")
        print(f"SKIP kernel tests: triton not importable ({e})")
        return
    import os
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    dev = "cuda" if torch.cuda.is_available() and not interp else "cpu"
    cases = [(300, 16, 1, torch.float16), (300, 16, 3, torch.float16), (200, 5, 2, torch.float16), (130, 1, 2, torch.float16)]
    if dev == "cuda":
        cases += [(8192, 16, None, torch.bfloat16), (8192, 16, None, torch.float16), (16385, 16, None, torch.bfloat16),
                  (16384, 16, 37, torch.bfloat16), (16384, 16, None, torch.bfloat16), (32768, 16, None, torch.bfloat16)]
    for S, Q, nsplit, dt in cases:
        q, k, v = mk(S, Q, dt, dev)
        out = kv_host_attn(q, k, v, nsplit=nsplit).float().cpu()
        ref = sdpa_ref(q.float().cpu(), k.float().cpu(), v.float().cpu())
        d = (out - ref).abs().max().item()
        tol = 5e-3 if dt == torch.float16 else 2e-2  # p is rounded to the KV dtype before P@V
        assert d < tol, (S, Q, nsplit, dt, d)
        print(f"kernel [{dev}] S={S} Q={Q} nsplit={nsplit} {dt}: max abs diff {d:.2e}")


if __name__ == "__main__":
    test_reference()
    test_merge_matches_full_softmax()
    test_kernel()
    print("kv_host_attn tests done")
