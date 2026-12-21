# Load test: gpt2

Streaming chat requests, 48 tokens each, greedy. Server on cuda, float32.

| Users at once | TTFT p50 (ms) | TTFT p95 (ms) | Time between tokens (ms) | Throughput (tokens/s) |
| --- | --- | --- | --- | --- |
| 1 | 23 | 28 | 15 | 60.8 |
| 4 | 58 | 73 | 35 | 111.0 |
| 8 | 87 | 111 | 67 | 118.5 |
| 16 | 192 | 207 | 113 | 138.6 |

Engine stats after the run: `{"steps": 486, "preemptions": 0, "num_blocks": 227, "blocks_used": 0, "peak_blocks": 64, "peak_running": 16, "running": 0, "waiting": 0, "prefix_cache_hit_rate": 0.439, "kv_cache_mb": 255.4}`
