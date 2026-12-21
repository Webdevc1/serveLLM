# Serving engine benchmark: gpt2

32 requests, prompts 16-96 tokens, outputs 8-128 tokens (different per request), greedy, at most 8 at once. Hardware: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, device cuda:0, PyTorch 2.15.0+cu132.

## Throughput

| Method | Time (s) | Useful tokens/s | Speedup |
| --- | --- | --- | --- |
| One request at a time | 24.57 | 102.5 | 1.0x |
| Static batching | 5.27 | 477.8 | 4.7x |
| Continuous batching | 4.94 | 509.8 | 5.0x |
| Continuous batching + CUDA graphs (328 of 352 steps replayed) | 2.09 | 1205.9 | 11.8x |

## KV cache memory

- Paged cache, peak in use: **82.1 MB** (73 blocks of 16 tokens)
- Reserving max length (1024 tokens) for each of the 8 concurrent requests would need: **576.0 MB**
- Engine steps: 352, preemptions: 0

## Prefix caching (16 requests sharing a 256-token system prompt)

| Prefix cache | Time (s) | Mean time to first token (ms) | Prompt tokens served from cache |
| --- | --- | --- | --- |
| off | 0.32 | 136 | 0% |
| on | 0.22 | 91 | 88% |
