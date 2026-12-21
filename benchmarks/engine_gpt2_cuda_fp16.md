# Serving engine benchmark: gpt2

32 requests, prompts 16-96 tokens, outputs 8-128 tokens (different per request), greedy, at most 8 at once. Hardware: AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD, device cuda:0, float16, PyTorch 2.15.0+cu132.

## Throughput

| Method | Time (s) | Useful tokens/s | Speedup |
| --- | --- | --- | --- |
| One request at a time | 30.33 | 83.1 | 1.0x |
| Static batching | 6.17 | 408.4 | 4.9x |
| Continuous batching | 4.31 | 584.5 | 7.0x |
| Continuous batching + CUDA graphs (328 of 352 steps replayed) | 1.25 | 2011.4 | 24.2x |

## KV cache memory

- Paged cache, peak in use: **41.1 MB** (73 blocks of 16 tokens)
- Reserving max length (1024 tokens) for each of the 8 concurrent requests would need: **288.0 MB**
- Engine steps: 352, preemptions: 0

## Prefix caching (16 requests sharing a 256-token system prompt)

| Prefix cache | Time (s) | Mean time to first token (ms) | Prompt tokens served from cache |
| --- | --- | --- | --- |
| off | 0.39 | 170 | 0% |
| on | 0.27 | 128 | 88% |
