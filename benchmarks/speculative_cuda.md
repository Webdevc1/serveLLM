# Speculative decoding: smollm2 drafted by smollm2-135m

Greedy, 96 tokens x 3 prompts, device cuda.

| Method | Tokens/s | Speedup | Acceptance rate | Tokens per target pass | Same output |
| --- | --- | --- | --- | --- | --- |
| Target alone | 22.6 | 1.0x | - | 1.0 | - |
| Speculative, k=2 | 13.7 | 0.61x | 70% | 2.36 | yes |
| Speculative, k=4 | 14.5 | 0.64x | 57% | 3.24 | yes |
| Speculative, k=6 | 13.2 | 0.58x | 47% | 3.69 | yes |

Speedup depends on the size gap between the models and on the hardware: on a CPU the target's forward pass is not as dominated by memory reads as on a GPU.
