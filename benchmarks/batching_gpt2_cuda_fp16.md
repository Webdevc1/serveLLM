# Batching benchmark: gpt2

32-token prompts, 64 new tokens each, greedy, float16. NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.

| Batch size | Time (s) | Throughput (tokens/s) | Per-prompt speed (tokens/s) |
| --- | --- | --- | --- |
| 1 | 0.71 | 90.6 (1.0x) | 90.6 |
| 4 | 0.75 | 341.0 (3.8x) | 85.2 |
| 8 | 0.74 | 688.3 (7.6x) | 86.0 |
| 16 | 0.76 | 1341.5 (14.8x) | 83.8 |
| 32 | 0.76 | 2688.3 (29.7x) | 84.0 |
| 64 | 0.76 | 5392.4 (59.5x) | 84.3 |
