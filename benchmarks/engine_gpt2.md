# Serving engine benchmark: gpt2

12 requests, prompts 16-96 tokens, outputs 8-64 tokens (different per request), greedy, at most 8 at once. Hardware: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, device cpu, PyTorch 2.15.0+cpu.

## Throughput

| Method | Time (s) | Useful tokens/s | Speedup |
| --- | --- | --- | --- |
| One request at a time | 16.58 | 27.3 | 1.0x |
| Static batching | 10.57 | 42.8 | 1.6x |
| Continuous batching | 6.72 | 67.3 | 2.5x |

## KV cache memory

- Paged cache, peak in use: **58.5 MB** (52 blocks of 16 tokens)
- Reserving max length (1024 tokens) for each of the 8 concurrent requests would need: **576.0 MB**
- Engine steps: 85, preemptions: 0

## Prefix caching (8 requests sharing a 128-token system prompt)

| Prefix cache | Time (s) | Mean time to first token (ms) | Prompt tokens served from cache |
| --- | --- | --- | --- |
| off | 1.25 | 506 | 0% |
| on | 0.83 | 157 | 78% |
