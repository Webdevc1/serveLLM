"""Starts the ServeLLM API server (continuous batching, paged KV cache, prefix caching).

  python serve.py --model weights/smollm2
  python serve.py --model weights/smollm2 --device cuda --dtype float16
  python serve.py --model weights/smollm2 --quantize 8

Test it from another window:
  curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" ^
       -d "{\"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of India?\"}]}"
"""
import argparse

import uvicorn

from servellm.server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="weights/smollm2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--quantize", type=int, choices=[8, 4], default=None)
    parser.add_argument("--kv-cache-mb", type=float, default=256)
    parser.add_argument("--max-batch-tokens", type=int, default=512)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cuda-graph", action="store_true", help="replay decode steps as CUDA graphs (GPU)")
    args = parser.parse_args()
    app = create_app(args.model, device=args.device, dtype=args.dtype, quantize=args.quantize,
                     kv_cache_mb=args.kv_cache_mb, max_batch_tokens=args.max_batch_tokens,
                     cuda_graphs=args.cuda_graph)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
