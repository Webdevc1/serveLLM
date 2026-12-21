# Batching benchmark: gpt2

32-token prompts, 64 new tokens each, greedy, float32. NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.

| Batch size | Time (s) | Throughput (tokens/s) | Per-prompt speed (tokens/s) |
| --- | --- | --- | --- |
| 1 | 0.78 | 82.1 (1.0x) | 82.1 |
| 4 | 0.95 | 270.3 (3.3x) | 67.6 |
| 8 | 0.88 | 583.1 (7.1x) | 72.9 |
| 16 | 0.70 | 1461.5 (17.8x) | 91.3 |
| 32 | 0.75 | 2719.4 (33.1x) | 85.0 |
| 64 | 0.80 | 5095.2 (62.0x) | 79.6 |
