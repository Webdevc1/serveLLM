"""Weeks 5, 6 and 9: what the serving engine buys you.

  python bench_engine.py [--model weights/gpt2] [--quick]

1. Throughput: one request at a time vs static batching vs continuous batching, on requests
   with very different output lengths (where static batching wastes the most time).
2. Memory: paged KV cache peak vs reserving max_len for every request.
3. Prefix caching: many requests sharing one long system prompt, cache off vs on.
"""
import argparse
import platform
import random
import statistics
from pathlib import Path
from time import perf_counter

import torch

from servellm.engine import Engine, SamplingParams
from servellm.generation import generate_batch, stream
from servellm.loader import DTYPES, load_model, result_suffix


def run(engine, prompts, params):
    seqs = [engine.add_request(p, sp) for p, sp in zip(prompts, params)]
    t0 = perf_counter()
    while engine.has_work():
        engine.step()
    return seqs, perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/gpt2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=list(DTYPES))
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.requests = 12

    random.seed(0)
    torch.manual_seed(0)
    model = load_model(args.model, dtype=args.dtype, device=args.device)
    dev = next(model.parameters()).device
    vocab = model(torch.zeros(1, 1, dtype=torch.long, device=dev)).shape[-1]
    rand = lambda n: torch.randint(0, vocab, (n,)).tolist()
    max_out = 64 if args.quick else 128
    prompts = [rand(random.randint(16, 96)) for _ in range(args.requests)]
    outs = [random.randint(8, max_out) for _ in range(args.requests)]
    useful = sum(outs)
    lines = [f"# Serving engine benchmark: {Path(args.model).name}", "",
             f"{args.requests} requests, prompts 16-96 tokens, outputs 8-{max_out} tokens (different per request), "
             f"greedy, at most {args.concurrency} at once. Hardware: {platform.processor() or platform.machine()}, "
             f"device {dev}, {args.dtype}, PyTorch {torch.__version__}.", ""]

    # 1. throughput
    t0 = perf_counter()
    for p, n in zip(prompts, outs):
        for _ in stream(model, torch.tensor([p]), n):
            pass
    t_one = perf_counter() - t0

    t0 = perf_counter()
    for i in range(0, len(prompts), args.concurrency):      # each group waits for its longest request
        generate_batch(model, prompts[i:i + args.concurrency], max(outs[i:i + args.concurrency]))
    t_static = perf_counter() - t0

    engine = Engine(model, max_seqs=args.concurrency)
    engine_seqs, t_cont = run(engine, prompts, [SamplingParams(max_tokens=n) for n in outs])
    st = engine.stats()
    methods = [("One request at a time", t_one), ("Static batching", t_static), ("Continuous batching", t_cont)]

    if dev.type == "cuda":                                    # Week 14: decode steps as CUDA graphs
        g_engine = Engine(model, max_seqs=args.concurrency, cuda_graphs=True)
        g_engine.capture_graphs()                             # recorded up front, like a server warming up
        g_seqs, t_graph = run(g_engine, prompts, [SamplingParams(max_tokens=n) for n in outs])
        g_st = g_engine.stats()
        same = [s.output for s in g_seqs] == [s.output for s in engine_seqs]
        methods.append((f"Continuous batching + CUDA graphs ({g_st['graph_replays']} of {g_st['steps']} steps replayed"
                        f"{'' if same else ', OUTPUT DIFFERS'})", t_graph))

    lines += ["## Throughput", "", "| Method | Time (s) | Useful tokens/s | Speedup |", "| --- | --- | --- | --- |"]
    for name, t in methods:
        lines.append(f"| {name} | {t:.2f} | {useful / t:.1f} | {t_one / t:.1f}x |")
        print(lines[-1], flush=True)

    # 2. memory
    per_token = engine.bytes_per_block / engine.block_size
    paged_mb = st["peak_blocks"] * engine.bytes_per_block / 2**20
    reserved_mb = st["peak_running"] * model.max_len * per_token / 2**20
    lines += ["", "## KV cache memory", "",
              f"- Paged cache, peak in use: **{paged_mb:.1f} MB** ({st['peak_blocks']} blocks of {engine.block_size} tokens)",
              f"- Reserving max length ({model.max_len} tokens) for each of the {st['peak_running']} concurrent "
              f"requests would need: **{reserved_mb:.1f} MB**",
              f"- Engine steps: {st['steps']}, preemptions: {st['preemptions']}"]

    # 3. prefix caching
    system = rand(128 if args.quick else 256)
    questions = [rand(16) for _ in range(8 if args.quick else 16)]
    lines += ["", f"## Prefix caching ({len(questions)} requests sharing a {len(system)}-token system prompt)", "",
              "| Prefix cache | Time (s) | Mean time to first token (ms) | Prompt tokens served from cache |",
              "| --- | --- | --- | --- |"]
    for flag in (False, True):
        e = Engine(model, max_seqs=args.concurrency, prefix_caching=flag)
        run(e, [system + questions[0]], [SamplingParams(max_tokens=8)])        # first user warms the cache
        seqs, t = run(e, [system + q for q in questions[1:]], [SamplingParams(max_tokens=8)] * (len(questions) - 1))
        ttft = statistics.mean(s.first_token_at - s.arrived for s in seqs) * 1000
        lines.append(f"| {'on' if flag else 'off'} | {t:.2f} | {ttft:.0f} | {e.bm.hit_rate():.0%} |")
        print(lines[-1], flush=True)

    Path("benchmarks").mkdir(exist_ok=True)
    suffix = result_suffix(args.device, args.dtype)          # GPU / half-precision results get their own file
    out = Path(f"benchmarks/engine_{Path(args.model).name}{suffix}.md")
    out.write_text("\n".join(lines) + "\n")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
