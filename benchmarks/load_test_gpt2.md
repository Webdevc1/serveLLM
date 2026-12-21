# Load test: gpt2

Streaming chat requests, 48 tokens each, greedy.

| Users at once | TTFT p50 (ms) | TTFT p95 (ms) | Time between tokens (ms) | Throughput (tokens/s) |
| --- | --- | --- | --- | --- |
| 1 | 49 | 50 | 35 | 27.9 |
| 4 | 113 | 119 | 66 | 59.6 |
| 8 | 174 | 205 | 102 | 77.4 |

Engine stats after the run: `{"steps": 388, "preemptions": 0, "num_blocks": 227, "blocks_used": 0, "peak_blocks": 32, "peak_running": 8, "running": 0, "waiting": 0, "prefix_cache_hit_rate": 0.403, "kv_cache_mb": 255.4}`
