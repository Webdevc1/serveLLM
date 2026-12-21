# ServeLLM vs Hugging Face: smollm2

Batch 1, greedy, 128 new tokens, float32 on cuda.

| Engine | Time (s) | Tokens/s |
| --- | --- | --- |
| ServeLLM | 5.88 | 21.8 |
| ServeLLM + CUDA graphs | 1.11 | 114.9 |
| Hugging Face transformers | 5.25 | 24.4 |

Identical tokens: **True**
