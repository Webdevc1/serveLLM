"""Week 9: many users at once against the server, streaming.

  python load_test.py --spawn weights/gpt2           # starts the server itself, then stops it
  python load_test.py --spawn weights/gpt2 --device cuda   # same, with the server on the GPU
  python load_test.py --url http://localhost:8000    # against a server you already started

Reports, per concurrency level: time to first token (p50 / p95), time between tokens, and
total throughput. With continuous batching, throughput should climb as users are added.
"""
import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx


MODEL_NAME = None   # some servers (vLLM) want the model name in every request


async def one(client, url, i, max_tokens):
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": f"Request {i}: tell me a short story about a robot."}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True}
    t0, stamps = time.perf_counter(), []
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            if json.loads(line[6:])["choices"][0]["delta"].get("content"):
                stamps.append(time.perf_counter())
    ttft = stamps[0] - t0 if stamps else float("nan")
    return ttft, [b - a for a, b in zip(stamps, stamps[1:])], len(stamps)


async def level(url, concurrency, n_requests, max_tokens):
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=None) as client:
        async def guarded(i):
            async with sem:
                return await one(client, url, i, max_tokens)
        t0 = time.perf_counter()
        results = await asyncio.gather(*(guarded(i) for i in range(n_requests)))
        wall = time.perf_counter() - t0
    ttfts = sorted(r[0] for r in results)
    itls = [x for r in results for x in r[1]]
    return {"c": concurrency, "p50": statistics.median(ttfts), "p95": ttfts[int(0.95 * (len(ttfts) - 1))],
            "itl": statistics.mean(itls) if itls else float("nan"), "tput": sum(r[2] for r in results) / wall}


def wait_ready(url, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("Server did not start in time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--spawn", default=None, help="model folder: start serve.py with it")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--model-name", default=None, help="model name to send (needed for vLLM)")
    ap.add_argument("--device", default="cpu", help="with --spawn: where the server runs")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"], help="with --spawn")
    ap.add_argument("--cuda-graph", action="store_true", help="with --spawn: server replays CUDA graphs")
    args = ap.parse_args()
    global MODEL_NAME
    MODEL_NAME = args.model_name

    proc, url = None, args.url or f"http://127.0.0.1:{args.port}"
    if args.spawn:
        proc = subprocess.Popen([sys.executable, "serve.py", "--model", args.spawn, "--port", str(args.port),
                                 "--device", args.device, "--dtype", args.dtype]
                                + (["--cuda-graph"] if args.cuda_graph else []))
        wait_ready(url)
    try:
        try:
            model = httpx.get(f"{url}/health").json()["model"]
        except Exception:
            model = (args.model_name or "external").split("/")[-1]
        rows = ["| Users at once | TTFT p50 (ms) | TTFT p95 (ms) | Time between tokens (ms) | Throughput (tokens/s) |",
                "| --- | --- | --- | --- | --- |"]
        for c in args.concurrency:
            r = asyncio.run(level(url, c, max(c * 2, 4), args.max_tokens))
            rows.append(f"| {r['c']} | {r['p50'] * 1000:.0f} | {r['p95'] * 1000:.0f} | {r['itl'] * 1000:.0f} | {r['tput']:.1f} |")
            print(rows[-1], flush=True)
        try:
            metrics = httpx.get(f"{url}/metrics").json()
        except Exception:
            metrics = {}
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=30)

    where = f" Server on {args.device}, {args.dtype}{', CUDA graphs' if args.cuda_graph else ''}." if args.spawn else ""
    report = "\n".join([f"# Load test: {model}", "", f"Streaming chat requests, {args.max_tokens} tokens each, greedy.{where}",
                        "", *rows, "", f"Engine stats after the run: `{json.dumps(metrics)}`", ""])
    Path("benchmarks").mkdir(exist_ok=True)
    short = {"float32": "", "float16": "_fp16", "bfloat16": "_bf16"}[args.dtype]   # (no torch import: this
    suffix = ((("" if args.device == "cpu" else "_" + args.device.split(":")[0]) + short)   # also tests other
              if args.spawn else "")                                             # servers, like vLLM)
    if args.spawn and args.cuda_graph:
        suffix += "_graphs"
    Path(f"benchmarks/load_test_{model}{suffix}.md").write_text(report)
    print(f"\nSaved benchmarks/load_test_{model}{suffix}.md")


if __name__ == "__main__":
    main()
