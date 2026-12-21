# Load test: gpt2

Streaming chat requests, 48 tokens each, greedy. Server on cuda, float32, CUDA graphs.

| Users at once | TTFT p50 (ms) | TTFT p95 (ms) | Time between tokens (ms) | Throughput (tokens/s) |
| --- | --- | --- | --- | --- |
| 1 | 18 | 19 | 3 | 269.9 |
| 4 | 22 | 59 | 4 | 916.2 |
| 8 | 32 | 97 | 4 | 1492.2 |
| 16 | 47 | 165 | 5 | 2148.8 |

Engine stats after the run: `{"steps": 492, "preemptions": 0, "num_blocks": 227, "blocks_used": 0, "peak_blocks": 64, "peak_running": 16, "running": 0, "waiting": 0, "prefix_cache_hit_rate": 0.439, "graph_replays": 478, "kv_cache_mb": 255.4}`
