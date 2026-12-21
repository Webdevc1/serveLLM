"""Triton kernels vs plain PyTorch. Skipped unless there's an NVIDIA GPU with Triton."""
import pytest
import torch
import torch.nn.functional as F

from servellm import kernels
from servellm.cache import dense_attention

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and kernels.HAS_TRITON),
                                reason="needs an NVIDIA GPU, CUDA PyTorch and Triton")


def test_rmsnorm():
    x, w = torch.randn(64, 960, device="cuda", dtype=torch.float16), torch.randn(960, device="cuda", dtype=torch.float16)
    ref = w.float() * x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    assert (kernels.rmsnorm(x, w, 1e-5).float() - ref).abs().max() < 2e-2


def test_silu_mul():
    g, u = (torch.randn(33, 1000, device="cuda", dtype=torch.float16) for _ in range(2))
    assert (kernels.silu_mul(g, u).float() - (F.silu(g.float()) * u.float())).abs().max() < 2e-2


@pytest.mark.parametrize("T", [1, 17, 64, 200])
@pytest.mark.parametrize("kv_heads", [4, 2])
def test_flash_attention(T, kv_heads):
    q = torch.randn(2, 4, T, 64, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(2, kv_heads, T, 64, device="cuda", dtype=torch.float16) for _ in range(2))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device="cuda"), diagonal=1)
    ref = dense_attention(q.float(), k.float(), v.float(), mask)
    assert (kernels.flash_attention(q, k, v).float() - ref).abs().max() < 2e-2


# ---- Week 15: PagedAttention decode kernel ----

def paged_setup(dtype, heads, kv_heads, lens, bs=16, D=64, extra_width=2):
    """A paged cache of random keys/values; each sequence's blocks scattered at random."""
    torch.manual_seed(0)
    n_blocks = sum(-(-n // bs) for n in lens) + 3
    kc = torch.randn(n_blocks, kv_heads, bs, D, device="cuda", dtype=dtype)
    vc = torch.randn_like(kc)
    perm, tables, i = torch.randperm(n_blocks).tolist(), [], 0
    for n in lens:
        nb = -(-n // bs)
        tables.append(perm[i:i + nb])
        i += nb
    width = max(len(t) for t in tables) + extra_width              # extra width must be ignored
    padded = torch.tensor([t + [0] * (width - len(t)) for t in tables], device="cuda")
    q = torch.randn(len(lens), heads, D, device="cuda", dtype=dtype)
    return q, kc, vc, padded, torch.tensor(lens, device="cuda")


def paged_reference(q, kc, vc, tables, lens):
    """Gather each sequence's blocks in order, then plain attention in float32."""
    out = []
    for g, n in enumerate(lens.tolist()):
        KV, D = kc.shape[1], kc.shape[3]
        k = kc[tables[g]].transpose(0, 1).reshape(KV, -1, D)[:, :n].float()
        v = vc[tables[g]].transpose(0, 1).reshape(KV, -1, D)[:, :n].float()
        out.append(dense_attention(q[g][None, :, None].float(), k[None], v[None])[0, :, 0])
    return torch.stack(out)


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.float32, 1e-4)])
@pytest.mark.parametrize("heads,kv_heads", [(12, 12), (15, 5), (9, 3)])
def test_paged_decode_attention(dtype, tol, heads, kv_heads):
    lens = [1, 15, 16, 17, 100, 300]                               # partly full last blocks, one token
    q, kc, vc, tables, lens_t = paged_setup(dtype, heads, kv_heads, lens)
    got = kernels.paged_decode_attention(q, kc, vc, tables, lens_t)
    assert (got.float() - paged_reference(q, kc, vc, tables, lens_t)).abs().max().item() < tol


def test_paged_decode_attention_with_strided_inputs():
    """The engine passes q as a transposed view, and CUDA graphs pass tables and lengths as
    columns of one packed tensor: neither is contiguous."""
    q, kc, vc, tables, lens = paged_setup(torch.float16, 15, 5, [5, 40, 77])
    want = kernels.paged_decode_attention(q, kc, vc, tables, lens)
    packed = torch.cat([lens[:, None], tables], dim=1)
    q_view = q.transpose(0, 1).contiguous().transpose(0, 1)         # same values, other strides
    got = kernels.paged_decode_attention(q_view, kc, vc, packed[:, 1:], packed[:, 0])
    assert torch.equal(want, got)
