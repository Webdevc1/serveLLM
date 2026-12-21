# ServeLLM vs Hugging Face: smollm2

Batch 1, greedy, 128 new tokens, float32 on cuda.

| Engine | Time (s) | Tokens/s |
| --- | --- | --- |
| ServeLLM | 5.40 | 23.7 |
| Hugging Face transformers | 5.03 | 25.4 |

Identical tokens: **True**
