# KV cache benchmark

GPT-2 small (124M), float32, batch 1, 128 new tokens, greedy. Hardware: NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.

| Prompt tokens | KV cache | TTFT (ms) | Decode (tokens/s) | Total (s) |
| --- | --- | --- | --- | --- |
| 16 | off | 14 | 87.6 | 1.46 |
| 16 | on | 12 | 98.9 | 1.30 |
| 16 | on + CUDA graph | 11 | 381.6 | 0.34 |
| 128 | off | 11 | 72.9 | 1.75 |
| 128 | on | 11 | 88.9 | 1.44 |
| 128 | on + CUDA graph | 18 | 378.0 | 0.35 |
| 512 | off | 26 | 26.5 | 4.83 |
| 512 | on | 29 | 85.9 | 1.51 |
| 512 | on + CUDA graph | 24 | 349.9 | 0.39 |

- 16-token prompt: decode is 1.1x faster with the KV cache, and 3.9x faster again with CUDA graphs
- 128-token prompt: decode is 1.2x faster with the KV cache, and 4.3x faster again with CUDA graphs
- 512-token prompt: decode is 3.2x faster with the KV cache, and 4.1x faster again with CUDA graphs
