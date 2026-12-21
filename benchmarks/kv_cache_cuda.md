# KV cache benchmark

GPT-2 small (124M), float32, batch 1, 128 new tokens, greedy. Hardware: NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.

| Prompt tokens | KV cache | TTFT (ms) | Decode (tokens/s) | Total (s) |
| --- | --- | --- | --- | --- |
| 16 | off | 11 | 73.7 | 1.73 |
| 16 | on | 16 | 85.4 | 1.50 |
| 128 | off | 15 | 65.0 | 1.97 |
| 128 | on | 11 | 105.5 | 1.22 |
| 512 | off | 23 | 27.5 | 4.64 |
| 512 | on | 28 | 92.5 | 1.40 |

- 16-token prompt: decode is 1.2x faster with the KV cache
- 128-token prompt: decode is 1.6x faster with the KV cache
- 512-token prompt: decode is 3.4x faster with the KV cache
