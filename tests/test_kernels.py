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
