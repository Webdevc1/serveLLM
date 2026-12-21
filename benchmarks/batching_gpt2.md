# Batching benchmark: gpt2

32-token prompts, 64 new tokens each, greedy, fp32. AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, 8 threads, PyTorch 2.15.0+cpu.

| Batch size | Time (s) | Throughput (tokens/s) | Per-prompt speed (tokens/s) |
| --- | --- | --- | --- |
| 1 | 2.23 | 28.7 (1.0x) | 28.7 |
| 4 | 3.87 | 66.2 (2.3x) | 16.5 |
| 8 | 6.07 | 84.4 (2.9x) | 10.6 |
| 16 | 6.83 | 149.9 (5.2x) | 9.4 |
