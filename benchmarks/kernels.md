# Triton kernels

GPU: NVIDIA GeForce RTX 4060 Laptop GPU, fp16.

| Operation | Shape | PyTorch (ms) | Triton (ms) | Speedup | Max error |
| --- | --- | --- | --- | --- | --- |
| RMSNorm | 4096 x 2048 | 1.795 | 0.056 | 32.1x | 3.9e-03 |
| SiLU x up | 4096 x 8192 | 1.477 | 0.890 | 1.7x | 7.8e-03 |
| Attention (naive) | 16 heads x 512 tokens | 0.389 | 0.073 | 5.3x | 2.0e-03 |
| Attention (PyTorch SDPA) | 16 heads x 512 tokens | 0.046 | 0.073 | 0.6x | - |
| Attention (naive) | 16 heads x 1024 tokens | 3.038 | 0.125 | 24.4x | 2.0e-03 |
| Attention (PyTorch SDPA) | 16 heads x 1024 tokens | 0.135 | 0.125 | 1.1x | - |
| Attention (naive) | 16 heads x 2048 tokens | 12.150 | 0.429 | 28.3x | 2.0e-03 |
| Attention (PyTorch SDPA) | 16 heads x 2048 tokens | 0.440 | 0.429 | 1.0x | - |
