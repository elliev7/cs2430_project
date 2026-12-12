"""
kv_host_attn.py -- Triton KV-stationary split-K attention for the DFlash verify block (DirectKV port).

Tested on an A40 (test_kv_host_attn.py passes, bf16 and fp16; K/V in HBM and bench with mapped host memory).
NOT tested: the Triton interpreter path (TRITON_INTERPRET=1, not runnable on the dev box), GH200, B > 1.
Same tiling and math as kv_host_attn_ref.py (read that first):
  grid = (B*Hkv, NSPLIT). Program (bh, s) owns one KV head and key range [s*chunk, (s+1)*chunk).
  Query rows = G q heads x Q block positions padded to BLOCK_M=64, held in registers for the whole loop.
  K/V tiles [BLOCK_N, D] are loaded once each from whatever pointer is passed (HBM or GPU-mapped
  pinned host memory), fp32 accumulation, online softmax. Output: per-split normalised partial O
  and LSE; on CUDA a second Triton kernel (_merge_kernel, NS is a runtime arg) LSE-merges them; on CPU
  the merge is torch (kv_host_attn_ref.merge_lse).
Constraints: Q*G <= 64, D = 128 (any pow2 >= 16), K/V fp16/bf16 [S,B,Hkv,D] with unit stride on D.
"""

import math

import torch
import triton
import triton.language as tl

from kvoffload.kv_host_attn_ref import merge_lse, rows_unview, rows_view

BLOCK_M = 64
BLOCK_N = 64


@triton.jit
def _kv_host_attn_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,
    S, chunk, scale,
    stride_ks, stride_kb, stride_kh,   # K and V must share strides
    Hq: tl.constexpr, Hkv: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // Hkv
    h = bh % Hkv
    G: tl.constexpr = Hq // Hkv

    rows = tl.arange(0, BLOCK_M)
    g = rows // Q
    qi = rows % Q
    row_ok = rows < G * Q
    d = tl.arange(0, D)

    # q [B,Hq,Q,D]: row (g,qi) of KV head h is q head h*G+g
    q_off = ((b * Hq + h * G + g) * Q + qi) * D
    q = tl.load(q_ptr + q_off[:, None] + d[None, :], mask=row_ok[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    lo = sp * chunk
    hi = tl.minimum(lo + chunk, S)
    last_vis = S - Q + qi  # key j visible iff j <= last_vis (bottom-right causal)
    kv_base = b * stride_kb + h * stride_kh
    for j0 in range(lo, hi, BLOCK_N):
        j = j0 + tl.arange(0, BLOCK_N)
        in_rng = j < hi
        kv_off = kv_base + j[:, None] * stride_ks + d[None, :]
        k = tl.load(k_ptr + kv_off, mask=in_rng[:, None], other=0.0)  # [N,D], read once
        v = tl.load(v_ptr + kv_off, mask=in_rng[:, None], other=0.0)
        s = tl.dot(q.to(k.dtype), tl.trans(k)) * scale                # [M,N] fp32
        ok = in_rng[None, :] & (j[None, :] <= last_vis[:, None])
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)         # row fully masked so far
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    o = acc / l_safe[:, None]
    lse = tl.where(l_i > 0, m_i + tl.log(l_safe), float("-inf"))
    # o_ptr [NS,B,Hkv,BLOCK_M,D], lse_ptr [NS,B,Hkv,BLOCK_M]
    nsb = tl.num_programs(0)
    base = (sp * nsb + bh) * BLOCK_M
    tl.store(o_ptr + (base + rows)[:, None] * D + d[None, :], o)
    tl.store(lse_ptr + base + rows, lse)


@triton.jit(do_not_specialize=["NS"])  # NS varies with context length: runtime arg, no recompile per value
def _merge_kernel(
    o_ptr, lse_ptr, out_ptr, NS, R: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
):
    # one program per (b, kv head): LSE-merge the NS partials for its R valid rows (same math as merge_lse)
    bh = tl.program_id(0)
    nsb = tl.num_programs(0)
    rows = tl.arange(0, BLOCK_M)
    ok = rows < R
    d = tl.arange(0, D)
    m = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    for s in range(NS):
        m = tl.maximum(m, tl.load(lse_ptr + (s * nsb + bh) * BLOCK_M + rows, mask=ok, other=float("-inf")))
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    l = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    for s in range(NS):
        base = (s * nsb + bh) * BLOCK_M + rows
        w = tl.exp(tl.load(lse_ptr + base, mask=ok, other=float("-inf")) - m_safe)  # -inf lse -> weight 0
        o = tl.load(o_ptr + base[:, None] * D + d[None, :], mask=ok[:, None], other=0.0)
        l += w
        acc += w[:, None] * o
    res = acc / tl.where(l > 0, l, 1.0)[:, None]
    # out [B,Hq,Q,D] contiguous == [B*Hkv, R, D] since row r = g*Q + qi
    tl.store(out_ptr + (bh * R + rows)[:, None] * D + d[None, :], res.to(out_ptr.dtype.element_ty), mask=ok[:, None])


def kv_host_attn(q, k, v, nsplit=None, scale=None):
    """q [B,Hq,Q,D] (HBM), k/v [S,B,Hkv,D] (HBM or mapped host). Returns [B,Hq,Q,D] in q.dtype."""
    B, Hq, Q, D = q.shape
    S, Bk, Hkv, Dk = k.shape
    G = Hq // Hkv
    assert Bk == B and Dk == D and G * Q <= BLOCK_M and k.stride() == v.stride() and k.stride(3) == 1
    assert q.is_contiguous()
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    if nsplit is None:  # fill the machine: ~4 programs per SM across B*Hkv heads, at least 1 tile each
        # Kept for mapped-host K/V (more programs in flight hide PCIe latency). For HBM K/V the A40 kernel-only
        # sweep prefers ~1 program per SM (nsplit=8 here: 0.071/0.129/0.243 ms vs 0.086/0.156/0.291 at 32-48).
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count if q.is_cuda else 4
        nsplit = max(1, min(S // BLOCK_N, (4 * sms) // (B * Hkv)))
    chunk = triton.cdiv(triton.cdiv(S, nsplit), BLOCK_N) * BLOCK_N
    nsplit = triton.cdiv(S, chunk)
    o = torch.empty(nsplit, B, Hkv, BLOCK_M, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(nsplit, B, Hkv, BLOCK_M, dtype=torch.float32, device=q.device)
    _kv_host_attn_kernel[(B * Hkv, nsplit)](
        q, k, v, o, lse, S, chunk, scale, k.stride(0), k.stride(1), k.stride(2),
        Hq=Hq, Hkv=Hkv, Q=Q, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    R = G * Q
    if not q.is_cuda:  # interpreter / CPU: torch merge
        out = merge_lse(o[..., :R, :], lse[..., :R])  # [B,Hkv,R,D]
        return rows_unview(out, Hq, Q).to(q.dtype)
    out = torch.empty_like(q)  # [B,Hq,Q,D]
    _merge_kernel[(B * Hkv,)](o, lse, out, nsplit, R=R, D=D, BLOCK_M=BLOCK_M)
    return out
