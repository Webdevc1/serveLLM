"""Week 8: Triton kernels vs PyTorch. Needs an NVIDIA GPU with Triton installed.

  python bench_kernels.py
"""
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from servellm import kernels
from servellm.cache import dense_attention


def timed(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    if not torch.cuda.is_available() or not kernels.HAS_TRITON:
        print("Skipping: needs an NVIDIA GPU, a CUDA build of PyTorch, and Triton.")
        return
    dev, dt = "cuda", torch.float16
    rows = ["| Operation | Shape | PyTorch (ms) | Triton (ms) | Speedup | Max error |", "| --- | --- | --- | --- | --- | --- |"]

    x, w = torch.randn(4096, 2048, device=dev, dtype=dt), torch.randn(2048, device=dev, dtype=dt)
    ref = lambda: (w.float() * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5))).to(dt)
    tri = lambda: kernels.rmsnorm(x, w, 1e-5)
    err = (ref().float() - tri().float()).abs().max().item()
    a, b = timed(ref), timed(tri)
    rows.append(f"| RMSNorm | 4096 x 2048 | {a:.3f} | {b:.3f} | {a / b:.1f}x | {err:.1e} |")

    g, u = torch.randn(4096, 8192, device=dev, dtype=dt), torch.randn(4096, 8192, device=dev, dtype=dt)
    ref = lambda: F.silu(g) * u
    tri = lambda: kernels.silu_mul(g, u)
    err = (ref().float() - tri().float()).abs().max().item()
    a, b = timed(ref), timed(tri)
    rows.append(f"| SiLU x up | 4096 x 8192 | {a:.3f} | {b:.3f} | {a / b:.1f}x | {err:.1e} |")

    for T in (512, 1024, 2048):
        q, k, v = (torch.randn(1, 16, T, 64, device=dev, dtype=dt) for _ in range(3))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
        naive = lambda: dense_attention(q, k, v, mask)
        sdpa = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
        tri = lambda: kernels.flash_attention(q, k, v)
        err = (naive().float() - tri().float()).abs().max().item()
        a, s, b = timed(naive, 20), timed(sdpa, 20), timed(tri, 20)
        rows.append(f"| Attention (naive) | 16 heads x {T} tokens | {a:.3f} | {b:.3f} | {a / b:.1f}x | {err:.1e} |")
        rows.append(f"| Attention (PyTorch SDPA) | 16 heads x {T} tokens | {s:.3f} | {b:.3f} | {s / b:.1f}x | - |")

    for r in rows:
        print(r)
    report = "\n".join(["# Triton kernels", "", f"GPU: {torch.cuda.get_device_name()}, fp16.", "", *rows, ""])
    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/kernels.md").write_text(report)
    print("\nSaved benchmarks/kernels.md")


if __name__ == "__main__":
    main()
