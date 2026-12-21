"""Week 10: speculative decoding speedup, and proof that the output is unchanged.

  python benchmark_speculative.py --target weights/smollm2 --draft weights/smollm2-135m
"""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from servellm.generation import stream
from servellm.loader import DTYPES, load_model, result_suffix
from servellm.speculative import speculative_generate
from servellm.tokenizer import Tokenizer

PROMPTS = ["Explain what a hash table is.", "Write a short poem about the monsoon.",
           "List three tips for a coding interview."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="weights/smollm2")
    ap.add_argument("--draft", default="weights/smollm2-135m")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=list(DTYPES))
    args = ap.parse_args()

    tok = Tokenizer(args.target)
    target = load_model(args.target, dtype=args.dtype, device=args.device)
    draft = load_model(args.draft, dtype=args.dtype, device=args.device)
    prompts = [torch.tensor([tok.encode(tok.format_chat([{"role": "user", "content": p}]))]) for p in PROMPTS]

    def timed_plain(graph=False):
        outs, t0 = [], perf_counter()
        for ids in prompts:
            outs.append([t.item() for t in stream(target, ids, args.tokens, cuda_graph=graph)])
        return outs, perf_counter() - t0

    def timed_spec(k, graph=False):
        t0, outs, acc, prop, calls = perf_counter(), [], 0, 0, 0
        for ids in prompts:
            out, st = speculative_generate(target, draft, ids, args.tokens, k=k, cuda_graph=graph)
            outs.append(out)
            acc, prop, calls = acc + st["accepted"], prop + st["proposed"], calls + st["target_calls"]
        return outs, perf_counter() - t0, acc / max(prop, 1), calls

    timed_plain()  # warm-up
    base_out, base_t = timed_plain()
    n_tokens = sum(len(o) for o in base_out)
    rows = ["| Method | Tokens/s | Speedup | Acceptance rate | Tokens per target pass | Same output |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| Target alone | {n_tokens / base_t:.1f} | 1.0x | - | 1.0 | - |"]
    print(rows[-1], flush=True)
    graph_modes = [False, True] if args.device.startswith("cuda") else [False]
    if True in graph_modes:                    # Week 13: the same, with every decode step a CUDA graph
        timed_plain(graph=True)                # warm-up: records the graphs
        outs, t = timed_plain(graph=True)
        rows.append(f"| Target alone + CUDA graph | {n_tokens / t:.1f} | {base_t / t:.2f}x | - | 1.0 | "
                    f"{'yes' if outs == base_out else 'NO'} |")
        print(rows[-1], flush=True)
    for graph in graph_modes:
        for k in args.k:
            if graph:
                timed_spec(k, graph=True)      # warm-up: records the (k+1)-token verify graph
            outs, t, rate, calls = timed_spec(k, graph)
            label = f"Speculative, k={k}" + (" + CUDA graph" if graph else "")
            rows.append(f"| {label} | {n_tokens / t:.1f} | {base_t / t:.2f}x | {rate:.0%} | "
                        f"{n_tokens / max(calls, 1):.2f} | {'yes' if outs == base_out else 'NO'} |")
            print(rows[-1], flush=True)

    report = "\n".join([f"# Speculative decoding: {Path(args.target).name} drafted by {Path(args.draft).name}", "",
                        f"Greedy, {args.tokens} tokens x {len(PROMPTS)} prompts, device {args.device}, {args.dtype}.", "", *rows, "",
                        "Speedup depends on the size gap between the models and on the hardware: on a CPU the "
                        "target's forward pass is not as dominated by memory reads as on a GPU.", ""])
    Path("benchmarks").mkdir(exist_ok=True)
    suffix = result_suffix(args.device, args.dtype)          # GPU / half-precision results get their own file
    name = Path(args.target).name
    out = Path(f"benchmarks/speculative{'' if name == 'smollm2' else '_' + name}{suffix}.md")
    out.write_text(report)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
