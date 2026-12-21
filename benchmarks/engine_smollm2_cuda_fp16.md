# Serving engine benchmark: smollm2

12 requests, prompts 16-96 tokens, outputs 8-64 tokens (different per request), greedy, at most 8 at once. Hardware: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, device cuda:0, float16, PyTorch 2.15.0+cu132.

## Throughput

| Method | Time (s) | Useful tokens/s | Speedup |
| --- | --- | --- | --- |
| One request at a time | 22.58 | 20.0 | 1.0x |
| Static batching | 6.94 | 65.1 | 3.3x |
| Continuous batching | 4.12 | 109.7 | 5.5x |
| Continuous batching + CUDA graphs (81 of 85 steps replayed) | 1.00 | 453.3 | 22.6x |

## KV cache memory

- Paged cache, peak in use: **32.5 MB** (52 blocks of 16 tokens)
- Reserving max length (8192 tokens) for each of the 8 concurrent requests would need: **2560.0 MB**
- Engine steps: 85, preemptions: 0

## Prefix caching (8 requests sharing a 128-token system prompt)

| Prefix cache | Time (s) | Mean time to first token (ms) | Prompt tokens served from cache |
| --- | --- | --- | --- |
| off | 0.55 | 195 | 0% |
| on | 0.46 | 185 | 78% |
