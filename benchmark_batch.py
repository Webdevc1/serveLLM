"""Measures how batching raises throughput.  python benchmark_batch.py [--model weights/gpt2]

Throughput = total new tokens per second across ALL prompts in the batch.
"""
import argparse
import platform
from pathlib import Path
from time import perf_counter

import torch

from servellm.generation import generate_batch
from servellm.loader import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="weights/gpt2")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = load_model(args.model)
    vocab = model(torch.zeros(1, 1, dtype=torch.long)).shape[-1]
    generate_batch(model, [[1, 2, 3]], 4)  # warm-up

    rows = ["| Batch size | Time (s) | Throughput (tokens/s) | Per-prompt speed (tokens/s) |",
            "| --- | --- | --- | --- |"]
    base = None
    for bs in args.batch_sizes:
        prompts = [torch.randint(0, vocab, (args.prompt_len,)).tolist() for _ in range(bs)]
        t0 = perf_counter()
        generate_batch(model, prompts, args.new_tokens)
        dt = perf_counter() - t0
        tput = bs * args.new_tokens / dt
        base = base or tput
        rows.append(f"| {bs} | {dt:.2f} | {tput:.1f} ({tput / base:.1f}x) | {args.new_tokens / dt:.1f} |")
        print(rows[-1], flush=True)

    hardware = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads, PyTorch {torch.__version__}"
    report = "\n".join([f"# Batching benchmark: {Path(args.model).name}", "",
                        f"{args.prompt_len}-token prompts, {args.new_tokens} new tokens each, greedy, fp32. {hardware}.",
                        "", *rows, ""])
    Path("benchmarks").mkdir(exist_ok=True)
    out = Path(f"benchmarks/batching_{Path(args.model).name}.md")
    out.write_text(report)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
