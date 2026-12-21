# ServeLLM vs Hugging Face: smollm2

Batch 1, greedy, 128 new tokens, float16 on cuda.

| Engine | Time (s) | Tokens/s |
| --- | --- | --- |
| ServeLLM | 6.15 | 20.8 |
| ServeLLM + CUDA graphs | 0.78 | 163.4 |
| Hugging Face transformers | 5.50 | 23.3 |

Identical tokens: **True**
