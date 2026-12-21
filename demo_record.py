"""Records a real streaming session for the README's demo GIF.

  python demo_record.py --device cuda --dtype float16 --cuda-graph

Starts serve.py, then records every streamed token with the time it arrived:
  1. one user asking a question;
  2. eight users at once (continuous batching).
Writes docs/demo_trace.json. docs/render_demo.py turns that into docs/demo.gif, replaying the
tokens at the times they really arrived: nothing in the GIF is typed or timed by hand.
"""
import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

QUESTION = "What is a KV cache in an LLM? Answer in three short sentences."
USERS = ["Name three rivers in India.", "Write a haiku about trains.", "What is 17 times 23?",
         "Give me a tip for learning Python.", "What does a GPU do?", "Suggest a name for a cat.",
         "Explain gravity to a child.", "What is the capital of Japan?"]


def wait_ready(url, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise RuntimeError("server did not start")


async def chat(client, url, question, max_tokens, t0):
    """Stream one reply. Returns [(seconds since t0, text), ...] for every piece of text."""
    body = {"messages": [{"role": "user", "content": question}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True}
    pieces = []
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            text = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if text:
                pieces.append((round(time.perf_counter() - t0, 4), text))
    return pieces


async def record(url, max_tokens):
    async with httpx.AsyncClient(timeout=None) as client:
        await chat(client, url, "Hello!", 8, time.perf_counter())          # warm-up
        t0 = time.perf_counter()
        single = await chat(client, url, QUESTION, max_tokens, t0)
        t0 = time.perf_counter()
        multi = await asyncio.gather(*(chat(client, url, q, 48, t0) for q in USERS))
    return single, multi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/smollm2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--out", default="docs/demo_trace.json")
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    cmd = [sys.executable, "serve.py", "--model", args.model, "--port", str(args.port),
           "--device", args.device, "--dtype", args.dtype] + (["--cuda-graph"] if args.cuda_graph else [])
    proc = subprocess.Popen(cmd)
    try:
        wait_ready(url)
        single, multi = asyncio.run(record(url, args.max_tokens))
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    gpu = "CPU"
    if args.device.startswith("cuda"):
        import torch
        gpu = torch.cuda.get_device_name()
    trace = {"model": Path(args.model).name, "hardware": gpu, "dtype": args.dtype, "cuda_graphs": args.cuda_graph,
             "single": {"question": QUESTION, "pieces": single},
             "multi": {"questions": USERS, "pieces": multi}}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(trace, indent=1), encoding="utf-8")
    n1 = len(single)
    n8 = sum(len(p) for p in multi)
    t8 = max(p[-1][0] for p in multi if p)
    print(f"one user: {n1} pieces in {single[-1][0]:.2f} s; eight users: {n8} pieces in {t8:.2f} s "
          f"({n8 / t8:.0f}/s). Saved {args.out}")


if __name__ == "__main__":
    main()
