"""Measures how much the KV cache speeds up generation.

  python benchmark.py                 # prints a table and saves benchmarks/kv_cache.md

TTFT = time to first token (how long the user waits before anything appears).
Decode speed = new tokens per second after the first one.
"""
import argparse
import platform
from pathlib import Path
from time import perf_counter

import torch

from servellm.generation import stream
from servellm.weights import load_gpt2


def run(model, ids, new_tokens, use_cache):
    gen = stream(model, ids, new_tokens, use_cache=use_cache)
    t0 = perf_counter()
    next(gen)
    ttft = perf_counter() - t0
    count = 1 + sum(1 for _ in gen)
    total = perf_counter() - t0
    return ttft, (count - 1) / (total - ttft), total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[16, 128, 512])
    parser.add_argument("--new-tokens", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(0)
    model, cfg = load_gpt2()
    run(model, torch.randint(0, cfg.vocab_size, (1, 8)), 4, True)  # warm-up

    rows = ["| Prompt tokens | KV cache | TTFT (ms) | Decode (tokens/s) | Total (s) |",
            "| --- | --- | --- | --- | --- |"]
    speedups = []
    for n in args.prompt_lens:
        n = min(n, cfg.n_positions - args.new_tokens)
        ids = torch.randint(0, cfg.vocab_size, (1, n))
        results = {}
        for use_cache in (False, True):
            ttft, tps, total = run(model, ids, args.new_tokens, use_cache)
            results[use_cache] = tps
            rows.append(f"| {n} | {'on' if use_cache else 'off'} | {ttft * 1000:.0f} | {tps:.1f} | {total:.2f} |")
            print(rows[-1], flush=True)
        speedups.append(f"- {n}-token prompt: decode is {results[True] / results[False]:.1f}x faster with the KV cache")

    hardware = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} CPU threads, PyTorch {torch.__version__}"
    report = "\n".join(["# KV cache benchmark", "", f"GPT-2 small (124M), fp32, batch 1, "
                        f"{args.new_tokens} new tokens, greedy. Hardware: {hardware}.", "", *rows, "", *speedups, ""])
    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/kv_cache.md").write_text(report)
    print("\n" + "\n".join(speedups) + "\n\nSaved benchmarks/kv_cache.md")


if __name__ == "__main__":
    main()
