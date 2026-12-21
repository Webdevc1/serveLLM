# Speculative decoding: smollm2-1.7b drafted by smollm2-135m

Greedy, 96 tokens x 3 prompts, device cuda, float16.

| Method | Tokens/s | Speedup | Acceptance rate | Tokens per target pass | Same output |
| --- | --- | --- | --- | --- | --- |
| Target alone | 29.4 | 1.0x | - | 1.0 | - |
| Target alone + CUDA graph | 57.9 | 1.97x | - | 1.0 | NO |
| Speculative, k=2 | 14.8 | 0.51x | 61% | 2.22 | yes |
| Speculative, k=4 | 13.1 | 0.45x | 47% | 2.85 | yes |
| Speculative, k=6 | 10.7 | 0.36x | 36% | 3.13 | yes |
| Speculative, k=2 + CUDA graph | 80.7 | 2.75x | 61% | 2.22 | NO |
| Speculative, k=4 + CUDA graph | 80.2 | 2.73x | 47% | 2.85 | NO |
| Speculative, k=6 + CUDA graph | 72.0 | 2.45x | 36% | 3.13 | NO |

Speedup depends on the size gap between the models and on the hardware: on a CPU the target's forward pass is not as dominated by memory reads as on a GPU.
