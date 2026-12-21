# KV cache benchmark

GPT-2 small (124M), fp32, batch 1, 64 new tokens, greedy. Hardware: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, 8 CPU threads, PyTorch 2.15.0+cpu.

| Prompt tokens | KV cache | TTFT (ms) | Decode (tokens/s) | Total (s) |
| --- | --- | --- | --- | --- |
| 16 | off | 86 | 9.5 | 6.69 |
| 16 | on | 83 | 29.7 | 2.21 |
| 256 | off | 251 | 3.6 | 17.84 |
| 256 | on | 254 | 26.2 | 2.66 |

- 16-token prompt: decode is 3.1x faster with the KV cache
- 256-token prompt: decode is 7.3x faster with the KV cache
