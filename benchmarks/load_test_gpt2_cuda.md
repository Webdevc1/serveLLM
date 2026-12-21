# Load test: gpt2

Streaming chat requests, 48 tokens each, greedy. Server on cuda, float32.

| Users at once | TTFT p50 (ms) | TTFT p95 (ms) | Time between tokens (ms) | Throughput (tokens/s) |
| --- | --- | --- | --- | --- |
| 1 | 18 | 19 | 13 | 67.7 |
| 4 | 50 | 57 | 14 | 277.6 |
| 8 | 51 | 70 | 15 | 504.6 |
| 16 | 83 | 143 | 17 | 849.9 |

Engine stats after the run: `{"steps": 487, "preemptions": 0, "num_blocks": 227, "blocks_used": 0, "peak_blocks": 64, "peak_running": 16, "running": 0, "waiting": 0, "prefix_cache_hit_rate": 0.439, "graph_replays": 0, "kv_cache_mb": 255.4}`
