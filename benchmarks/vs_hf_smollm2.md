# ServeLLM vs Hugging Face: smollm2

Batch 1, greedy, 64 new tokens, float32 on cpu.

| Engine | Time (s) | Tokens/s |
| --- | --- | --- |
| ServeLLM | 7.65 | 8.4 |
| Hugging Face transformers | 7.36 | 8.7 |

Identical tokens: **True**
