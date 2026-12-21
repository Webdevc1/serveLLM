"""Measures how much the KV cache speeds up generation.

  python benchmark.py                 # prints a table and saves benchmarks/kv_cache.md
  python benchmark.py --device cuda   # same on the GPU (plus CUDA graphs), saves benchmarks/kv_cache_cuda.md

TTFT = time to first token (how long the user waits before anything appears).
Decode speed = new tokens per second after the first one.
"""
import argparse
import platform
from pathlib import Path
from time import perf_counter

import torch

from servellm.generation import stream
from servellm.loader import DTYPES, result_suffix
from servellm.weights import load_gpt2


def sync(model):
    """GPU work runs asynchronously: wait for it before reading the clock."""
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()


def run(model, ids, new_tokens, use_cache, cuda_graph=False):
    gen = stream(model, ids, new_tokens, use_cache=use_cache, cuda_graph=cuda_graph)
    t0 = perf_counter()
    next(gen)
    sync(model)
    ttft = perf_counter() - t0
    count = 1 + sum(1 for _ in gen)
    sync(model)
    total = perf_counter() - t0
    return ttft, (count - 1) / (total - ttft), total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[16, 128, 512])
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=list(DTYPES))
    args = parser.parse_args()

    torch.manual_seed(0)
    model, cfg = load_gpt2(dtype=DTYPES[args.dtype])
    model = model.to(args.device)
    run(model, torch.randint(0, cfg.vocab_size, (1, 8)), 4, True)  # warm-up

    rows = ["| Prompt tokens | KV cache | TTFT (ms) | Decode (tokens/s) | Total (s) |",
            "| --- | --- | --- | --- | --- |"]
    speedups = []
    for n in args.prompt_lens:
        n = min(n, cfg.n_positions - args.new_tokens)
        ids = torch.randint(0, cfg.vocab_size, (1, n))
        results = {}
        modes = [("off", False, False), ("on", True, False)]
        if args.device.startswith("cuda"):
            modes.append(("on + CUDA graph", True, True))
            run(model, ids, args.new_tokens, True, cuda_graph=True)      # warm-up: records the graph
        for label, use_cache, graph in modes:
            ttft, tps, total = run(model, ids, args.new_tokens, use_cache, cuda_graph=graph)
            results[label] = tps
            rows.append(f"| {n} | {label} | {ttft * 1000:.0f} | {tps:.1f} | {total:.2f} |")
            print(rows[-1], flush=True)
        line = f"- {n}-token prompt: decode is {results['on'] / results['off']:.1f}x faster with the KV cache"
        if "on + CUDA graph" in results:
            line += f", and {results['on + CUDA graph'] / results['on']:.1f}x faster again with CUDA graphs"
        speedups.append(line)

    if args.device.startswith("cuda"):
        hardware = f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}"
    else:
        hardware = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} CPU threads, PyTorch {torch.__version__}"
    report = "\n".join(["# KV cache benchmark", "", f"GPT-2 small (124M), {args.dtype}, batch 1, "
                        f"{args.new_tokens} new tokens, greedy. Hardware: {hardware}.", "", *rows, "", *speedups, ""])
    Path("benchmarks").mkdir(exist_ok=True)
    suffix = result_suffix(args.device, args.dtype)          # GPU / half-precision results get their own file
    out = Path(f"benchmarks/kv_cache{suffix}.md")
    out.write_text(report)
    print("\n" + "\n".join(speedups) + f"\n\nSaved {out}")


if __name__ == "__main__":
    main()
