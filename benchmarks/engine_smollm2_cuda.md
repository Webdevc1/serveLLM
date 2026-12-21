# Serving engine benchmark: smollm2

12 requests, prompts 16-96 tokens, outputs 8-64 tokens (different per request), greedy, at most 8 at once. Hardware: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, device cuda:0, PyTorch 2.15.0+cu132.

## Throughput

| Method | Time (s) | Useful tokens/s | Speedup |
| --- | --- | --- | --- |
| One request at a time | 20.15 | 22.4 | 1.0x |
| Static batching | 5.29 | 85.4 | 3.8x |
| Continuous batching | 4.57 | 99.0 | 4.4x |
| Continuous batching + CUDA graphs (81 of 85 steps replayed) | 1.47 | 307.7 | 13.7x |

## KV cache memory

- Paged cache, peak in use: **65.0 MB** (52 blocks of 16 tokens)
- Reserving max length (8192 tokens) for each of the 8 concurrent requests would need: **5120.0 MB**
- Engine steps: 85, preemptions: 0

## Prefix caching (8 requests sharing a 128-token system prompt)

| Prefix cache | Time (s) | Mean time to first token (ms) | Prompt tokens served from cache |
| --- | --- | --- | --- |
| off | 0.59 | 168 | 0% |
| on | 0.51 | 161 | 78% |
