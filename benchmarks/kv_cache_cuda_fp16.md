# KV cache benchmark

GPT-2 small (124M), float16, batch 1, 128 new tokens, greedy. Hardware: NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.

| Prompt tokens | KV cache | TTFT (ms) | Decode (tokens/s) | Total (s) |
| --- | --- | --- | --- | --- |
| 16 | off | 8 | 135.9 | 0.94 |
| 16 | on | 7 | 96.0 | 1.33 |
| 16 | on + CUDA graph | 7 | 538.2 | 0.24 |
| 128 | off | 8 | 127.7 | 1.00 |
| 128 | on | 8 | 96.6 | 1.32 |
| 128 | on + CUDA graph | 11 | 621.6 | 0.21 |
| 512 | off | 10 | 95.3 | 1.34 |
| 512 | on | 10 | 91.5 | 1.40 |
| 512 | on + CUDA graph | 10 | 580.0 | 0.23 |

- 16-token prompt: decode is 0.7x faster with the KV cache, and 5.6x faster again with CUDA graphs
- 128-token prompt: decode is 0.8x faster with the KV cache, and 6.4x faster again with CUDA graphs
- 512-token prompt: decode is 1.0x faster with the KV cache, and 6.3x faster again with CUDA graphs
