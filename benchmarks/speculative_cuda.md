# Speculative decoding: smollm2 drafted by smollm2-135m

Greedy, 96 tokens x 3 prompts, device cuda.

| Method | Tokens/s | Speedup | Acceptance rate | Tokens per target pass | Same output |
| --- | --- | --- | --- | --- | --- |
| Target alone | 22.1 | 1.0x | - | 1.0 | - |
| Target alone + CUDA graph | 113.9 | 5.15x | - | 1.0 | yes |
| Speculative, k=2 | 13.4 | 0.60x | 70% | 2.36 | yes |
| Speculative, k=4 | 15.6 | 0.71x | 57% | 3.24 | yes |
| Speculative, k=6 | 13.8 | 0.62x | 47% | 3.69 | yes |
| Speculative, k=2 + CUDA graph | 96.0 | 4.34x | 70% | 2.36 | yes |
| Speculative, k=4 + CUDA graph | 102.8 | 4.65x | 57% | 3.24 | yes |
| Speculative, k=6 + CUDA graph | 91.6 | 4.14x | 47% | 3.69 | yes |

Speedup depends on the size gap between the models and on the hardware: on a CPU the target's forward pass is not as dominated by memory reads as on a GPU.
