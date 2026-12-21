# Load test: gpt2

Streaming chat requests, 48 tokens each, greedy. Server on cuda, float16, CUDA graphs.

| Users at once | TTFT p50 (ms) | TTFT p95 (ms) | Time between tokens (ms) | Throughput (tokens/s) |
| --- | --- | --- | --- | --- |
| 1 | 27 | 27 | 2 | 334.8 |
| 4 | 22 | 51 | 2 | 1418.2 |
| 8 | 33 | 97 | 2 | 2161.9 |
| 16 | 57 | 188 | 3 | 2674.3 |
| 32 | 103 | 353 | 7 | 2838.1 |
| 64 | 211 | 597 | 13 | 2873.0 |

Engine stats after the run: `{"steps": 733, "preemptions": 0, "num_blocks": 455, "blocks_used": 0, "peak_blocks": 256, "peak_running": 64, "running": 0, "waiting": 0, "prefix_cache_hit_rate": 0.463, "graph_replays": 711, "kv_cache_mb": 255.9}`
