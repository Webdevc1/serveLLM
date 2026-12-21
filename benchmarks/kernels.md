# Triton kernels

GPU: NVIDIA GeForce RTX 4060 Laptop GPU, fp16.

| Operation | Shape | PyTorch (ms) | Triton (ms) | Speedup | Max error |
| --- | --- | --- | --- | --- | --- |
| RMSNorm | 4096 x 2048 | 1.965 | 0.045 | 43.9x | 3.9e-03 |
| SiLU x up | 4096 x 8192 | 1.580 | 0.930 | 1.7x | 7.8e-03 |
| Attention (naive) | 16 heads x 512 tokens | 0.371 | 0.041 | 9.1x | 2.0e-03 |
| Attention (PyTorch SDPA) | 16 heads x 512 tokens | 0.045 | 0.041 | 1.1x | - |
| Attention (naive) | 16 heads x 1024 tokens | 3.246 | 0.144 | 22.5x | 2.0e-03 |
| Attention (PyTorch SDPA) | 16 heads x 1024 tokens | 0.134 | 0.144 | 0.9x | - |
| Attention (naive) | 16 heads x 2048 tokens | 12.048 | 0.447 | 27.0x | 2.0e-03 |
| Attention (PyTorch SDPA) | 16 heads x 2048 tokens | 0.467 | 0.447 | 1.0x | - |
| Paged attention, decode | 32 seqs x 64-1024 tokens, 12 heads | 2.451 | 0.229 | 10.7x | 4.9e-04 |
