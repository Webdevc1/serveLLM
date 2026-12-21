# Speculative decoding: smollm2 drafted by smollm2-135m

Greedy, 48 tokens x 3 prompts, device cpu.

| Method | Tokens/s | Speedup | Acceptance rate | Tokens per target pass | Same output |
| --- | --- | --- | --- | --- | --- |
| Target alone | 9.7 | 1.0x | - | 1.0 | - |
| Speculative, k=2 | 8.5 | 0.87x | 75% | 2.44 | yes |
| Speculative, k=4 | 7.9 | 0.81x | 58% | 3.13 | yes |
| Speculative, k=6 | 7.6 | 0.78x | 52% | 3.69 | yes |

Speedup depends on the size gap between the models and on the hardware: on a CPU the target's forward pass is not as dominated by memory reads as on a GPU.
