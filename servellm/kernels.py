"""Week 8: custom GPU kernels in Triton.

Why: on a GPU, most of the time in small ops goes on moving data between the big slow
memory (HBM) and the fast on-chip memory, not on maths. A "fused" kernel loads the data
once, does several steps, and writes once.

  rmsnorm         - square, mean, rsqrt, scale: one pass instead of ~5 separate PyTorch ops.
  silu_mul        - SwiGLU's silu(gate) * up in one pass.
  flash_attention - FlashAttention-style: processes keys in tiles with a running softmax,
                    so the full T x T score matrix is never written to memory.
  paged_decode_attention (Week 15) - PagedAttention for decoding: each sequence's keys and
                    values are read straight out of the paged KV cache, block by block through
                    its block table, with a running softmax. No gathered copy, no padding work:
                    a sequence costs what its own length costs. This is the core of vLLM.

These run only on an NVIDIA GPU with Triton installed (Linux, or the community
`triton-windows` package on Windows). Everywhere else ServeLLM silently uses plain PyTorch.
Set servellm.kernels.ENABLED = False to compare.
"""
import math

import torch

ENABLED = True

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # not installed, or no supported platform
    HAS_TRITON = False


def available(t: torch.Tensor) -> bool:
    return ENABLED and HAS_TRITON and t.is_cuda


def attention_ok(q: torch.Tensor) -> bool:
    return available(q) and q.dtype in (torch.float16, torch.bfloat16) and q.shape[-1] in (16, 32, 64, 128)


def paged_ok(q: torch.Tensor, block_size: int) -> bool:
    """Can paged_decode_attention run? (tl.dot needs every tile side to be at least 16.)"""
    return (available(q) and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and q.shape[-1] in (16, 32, 64, 128) and block_size in (16, 32, 64, 128))


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)                                   # one program per token
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * stride + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_kernel(G, U, Y, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + offs, (g * tl.sigmoid(g) * u).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _flash_attn_kernel(Q, K, V, O,
                           sqz, sqh, sqm, sqd, skz, skh, skn, skd,
                           svz, svh, svn, svd, soz, soh, som, sod,
                           H, N_CTX, scale,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
        start_m = tl.program_id(0)                               # which tile of queries
        off_hz = tl.program_id(1)                                # which (batch, head)
        z, h = off_hz // H, off_hz % H
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(Q + z * sqz + h * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqd,
                    mask=offs_m[:, None] < N_CTX, other=0.0)
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # running max of scores per row
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)                # running sum of exp(scores)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)      # running weighted sum of values

        hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX)            # causal: skip tiles fully in the future
        for start_n in range(0, hi, BLOCK_N):
            cols = start_n + offs_n
            k = tl.load(K + z * skz + h * skh + cols[None, :] * skn + offs_d[:, None] * skd,
                        mask=cols[None, :] < N_CTX, other=0.0)     # [D, BLOCK_N]
            s = tl.dot(q, k) * scale
            s = tl.where((offs_m[:, None] >= cols[None, :]) & (cols[None, :] < N_CTX), s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)                            # rescale what we had so far
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + z * svz + h * svh + cols[:, None] * svn + offs_d[None, :] * svd,
                        mask=cols[:, None] < N_CTX, other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / l_i[:, None]
        tl.store(O + z * soz + h * soh + offs_m[:, None] * som + offs_d[None, :] * sod,
                 acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


    @triton.jit
    def _paged_decode_kernel(Q, K, V, O, TABLES, LENS,
                             sqg, sqh, sqd, skb, skh, skt, skd, svb, svh, svt, svd,
                             sog, soh, sod, stg, stb, slg,
                             scale, GROUP,
                             BLOCK_H: tl.constexpr, BS: tl.constexpr, HEAD_DIM: tl.constexpr,
                             IEEE: tl.constexpr):
        g = tl.program_id(0)                                     # which sequence
        kvh = tl.program_id(1)                                   # which K/V head
        offs_h = tl.arange(0, BLOCK_H)                           # the query heads sharing it,
        heads = kvh * GROUP + offs_h                             # padded up to a tile of BLOCK_H
        hmask = offs_h < GROUP
        offs_t = tl.arange(0, BS)
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(Q + g * sqg + heads[:, None] * sqh + offs_d[None, :] * sqd,
                    mask=hmask[:, None], other=0.0)              # [BLOCK_H, D]
        n = tl.load(LENS + g * slg)                              # tokens this sequence attends over
        m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)

        for start in range(0, n, BS):                            # only this sequence's own blocks
            block = tl.load(TABLES + g * stg + (start // BS) * stb)   # logical -> physical block
            cols = start + offs_t
            k = tl.load(K + block * skb + kvh * skh + offs_t[None, :] * skt + offs_d[:, None] * skd)  # [D, BS]
            if IEEE:                                             # float32 models: exact maths, not TF32
                s = tl.dot(q, k, input_precision="ieee")
            else:
                s = tl.dot(q, k)
            s = s * scale
            s = tl.where(cols[None, :] < n, s, float("-inf"))   # the last block may be partly full
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)                          # rescale what we had so far
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + block * svb + kvh * svh + offs_t[:, None] * svt + offs_d[None, :] * svd)  # [BS, D]
            if IEEE:
                acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / l_i[:, None]
        tl.store(O + g * sog + heads[:, None] * soh + offs_d[None, :] * sod,
                 acc.to(O.dtype.element_ty), mask=hmask[:, None])


def rmsnorm(x, weight, eps):
    shape, N = x.shape, x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    _rmsnorm_kernel[(x2.shape[0],)](x2, weight, y, x2.stride(0), N, eps, BLOCK=triton.next_power_of_2(N))
    return y.view(shape)


def silu_mul(gate, up):
    gate, up = gate.contiguous(), up.contiguous()
    y = torch.empty_like(gate)
    n = gate.numel()
    _silu_mul_kernel[(triton.cdiv(n, 1024),)](gate, up, y, n, BLOCK=1024)
    return y


def paged_decode_attention(q, k_cache, v_cache, tables, lens):
    """One new token per sequence, attending over its paged KV cache.

    q: [G, H, D]   k_cache, v_cache: [num_blocks, KV, block_size, D]
    tables: [G, W] block tables (only the first ceil(len / block_size) entries are read)
    lens: [G] tokens each sequence attends over.   Returns [G, H, D].
    """
    G, H, D = q.shape
    KV, BS = k_cache.shape[1], k_cache.shape[2]
    group = H // KV
    o = torch.empty_like(q)
    _paged_decode_kernel[(G, KV)](
        q, k_cache, v_cache, o, tables, lens,
        *q.stride(), *k_cache.stride(), *v_cache.stride(), *o.stride(), *tables.stride(), lens.stride(0),
        1.0 / math.sqrt(D), group,
        BLOCK_H=max(16, triton.next_power_of_2(group)), BS=BS, HEAD_DIM=D, IEEE=q.dtype == torch.float32)
    return o


def flash_attention(q, k, v):
    """Causal attention, no cache.  q: [B, H, T, D]   k, v: [B, KV, T, D]."""
    n_rep = q.shape[1] // k.shape[1]
    if n_rep > 1:
        k, v = k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1)
    B, H, T, D = q.shape
    o = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 32          # small tiles: fit the 64 KB shared memory of T4-class GPUs
    grid = (triton.cdiv(T, BLOCK_M), B * H)
    _flash_attn_kernel[grid](q, k, v, o, *q.stride(), *k.stride(), *v.stride(), *o.stride(),
                             H, T, 1.0 / math.sqrt(D), BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D)
    return o
