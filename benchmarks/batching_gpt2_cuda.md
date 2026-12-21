# Batching benchmark: gpt2

32-token prompts, 64 new tokens each, greedy, float32. NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.

| Batch size | Time (s) | Throughput (tokens/s) | Per-prompt speed (tokens/s) |
| --- | --- | --- | --- |
| 1 | 0.66 | 97.5 (1.0x) | 97.5 |
| 4 | 0.71 | 358.8 (3.7x) | 89.7 |
| 8 | 0.68 | 750.4 (7.7x) | 93.8 |
| 16 | 0.80 | 1274.3 (13.1x) | 79.6 |
| 32 | 0.85 | 2404.3 (24.7x) | 75.1 |
| 64 | 1.00 | 4077.2 (41.8x) | 63.7 |
