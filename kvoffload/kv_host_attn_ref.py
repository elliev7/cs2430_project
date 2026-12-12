"""
kv_host_attn_ref.py -- pure-torch reference of the KV-stationary split-K attention for a verify block.

Tiling (DirectKV-style, CPU-memory aware): for each KV head, the query rows are all G = Hq/Hkv grouped
q heads x Q block positions (4 x 16 = 64 rows for Qwen3-8B). KV tiles are the OUTER loop and are
streamed exactly once; the 64 query rows are the inner dimension. The key range is cut into `nsplit`
chunks (one Triton program each); every chunk produces an unnormalised-then-normalised partial output
plus its log-sum-exp, and the partials are merged by LSE.

Shapes:  q [B, Hq, Q, D]   k, v [S, B, Hkv, D]  (S = prefix + Q block keys)   out [B, Hq, Q, D]
Mask:    causal, bottom-right aligned: query position qi sees keys j <= S - Q + qi.
"""

import math

import torch

NEG = float("-inf")


def rows_view(q, hkv):
    # [B, Hq, Q, D] -> [B, Hkv, G*Q, D]; row r = g*Q + qi (g = q head within the KV group)
    B, Hq, Q, D = q.shape
    return q.reshape(B, hkv, (Hq // hkv) * Q, D)


def rows_unview(o, hq, Q):
    B, Hkv, R, D = o.shape
    return o.reshape(B, hq, Q, D)


def visible(j0, j1, S, Q, G, device):
    # [G*Q, j1-j0] bool: key j visible to row r (position qi = r % Q)
    qi = torch.arange(G * Q, device=device) % Q
    j = torch.arange(j0, j1, device=device)
    return j[None, :] <= (S - Q + qi)[:, None]


def partial_attn(qr, k, v, j_lo, j_hi, S, Q, G, scale, tile):
    """One split: online softmax over keys [j_lo, j_hi) in tiles. Returns (o [B,Hkv,R,D] normalised, lse [B,Hkv,R]).
    k, v: [S,B,Hkv,D]. fp32 accumulation. Rows with no visible key in this split get lse=-inf, o=0."""
    B, Hkv, R, D = qr.shape
    qf = qr.float()
    m = torch.full((B, Hkv, R), NEG, device=qr.device)
    l = torch.zeros((B, Hkv, R), device=qr.device)
    acc = torch.zeros((B, Hkv, R, D), device=qr.device)
    for j0 in range(j_lo, j_hi, tile):
        j1 = min(j0 + tile, j_hi)
        kt = k[j0:j1].permute(1, 2, 0, 3).float()  # [B,Hkv,T,D]   (each KV tile read once)
        vt = v[j0:j1].permute(1, 2, 0, 3).float()
        s = torch.einsum("bhrd,bhtd->bhrt", qf, kt) * scale
        s = s.masked_fill(~visible(j0, j1, S, Q, G, qr.device), NEG)
        m_new = torch.maximum(m, s.amax(-1))
        m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)  # all-masked so far
        p = torch.exp(s - m_safe[..., None])
        alpha = torch.exp(torch.where(torch.isinf(m), torch.full_like(m, NEG), m - m_safe))
        l = l * alpha + p.sum(-1)
        acc = acc * alpha[..., None] + torch.einsum("bhrt,bhtd->bhrd", p, vt)
        m = m_new
    lse = torch.where(l > 0, m + torch.log(l.clamp_min(1e-30)), torch.full_like(l, NEG))
    o = acc / l.clamp_min(1e-30)[..., None]
    return o, lse


def merge_lse(os_, lses):
    """os_: [NS,B,Hkv,R,D] normalised partials, lses: [NS,B,Hkv,R] -> merged [B,Hkv,R,D]."""
    lse = torch.logsumexp(lses, dim=0)
    w = torch.exp(lses - lse[None])  # splits with lse=-inf get weight 0
    return (w[..., None] * os_).sum(0)


def kv_host_attn_ref(q, k, v, nsplit=4, tile=64, scale=None):
    B, Hq, Q, D = q.shape
    S, _, Hkv, _ = k.shape
    G = Hq // Hkv
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    qr = rows_view(q, Hkv)
    chunk = -(-(-(-S // nsplit)) // tile) * tile  # ceil(S/nsplit) rounded up to a tile multiple
    parts, lses = [], []
    for si in range(nsplit):
        lo, hi = si * chunk, min((si + 1) * chunk, S)
        if lo >= hi:
            continue
        o, lse = partial_attn(qr, k, v, lo, hi, S, Q, G, scale, tile)
        parts.append(o)
        lses.append(lse)
    out = merge_lse(torch.stack(parts), torch.stack(lses))
    return rows_unview(out, Hq, Q).to(q.dtype)


def sdpa_ref(q, k, v, scale=None):
    """Ground truth: repeat_kv + explicit bottom-right causal mask + torch SDPA."""
    B, Hq, Q, D = q.shape
    S, _, Hkv, _ = k.shape
    kk = k.permute(1, 2, 0, 3).repeat_interleave(Hq // Hkv, dim=1)  # [B,Hq,S,D]
    vv = v.permute(1, 2, 0, 3).repeat_interleave(Hq // Hkv, dim=1)
    mask = torch.arange(S)[None, :] <= (S - Q + torch.arange(Q))[:, None]
    return torch.nn.functional.scaled_dot_product_attention(q, kk, vv, attn_mask=mask.to(q.device), scale=scale)
