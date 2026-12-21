"""Why the CUDA-graph rows of the SmolLM2-1.7B float16 speculative benchmark say "Same output: NO".

For each benchmark prompt this runs the plain decode loop and the CUDA-graph decode loop, finds the first
token where they differ, and shows how close the model's top two choices were at that point. A gap far
smaller than usual means half-precision rounding tipped a near-tie (the two paths add the same numbers in
a different order); a large gap, or a difference at the very first token, would point to a real bug.

    python check_divergence.py [--model weights/smollm2-1.7b] [--tokens 96]
"""
import argparse
from pathlib import Path

import torch

from benchmark_speculative import PROMPTS
from servellm.generation import stream
from servellm.loader import load_model, result_suffix
from servellm.tokenizer import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/smollm2-1.7b")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()

    tok = Tokenizer(args.model)
    model = load_model(args.model, dtype=args.dtype, device="cuda")
    name = Path(args.model).name
    lines = [f"# Where plain and CUDA-graph decoding part: {name}", "",
             f"{args.tokens} greedy tokens per prompt, cuda, {args.dtype}.", "",
             "| Prompt | First different token | Plain picks | Graph picks | Gap there | Median gap | Plain = full recompute |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for line in lines:
        print(line, flush=True)
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(tok.format_chat([{"role": "user", "content": p}]))])
        plain = [t.item() for t in stream(model, ids, args.tokens)]
        [t.item() for t in stream(model, ids, args.tokens, cuda_graph=True)]       # records the graph
        graph = [t.item() for t in stream(model, ids, args.tokens, cuda_graph=True)]

        # Scores for every generated position in one no-cache pass over prompt + plain output.
        full = torch.tensor([ids[0].tolist() + plain], device="cuda")
        with torch.no_grad():
            scores = model(full)[0, ids.shape[1] - 1:ids.shape[1] - 1 + len(plain)].float()
        top2 = scores.topk(2, dim=-1).values
        gaps = top2[:, 0] - top2[:, 1]
        median = gaps.median().item()
        agree = (scores.argmax(-1).tolist() == plain)

        i = next((j for j in range(min(len(plain), len(graph))) if plain[j] != graph[j]), None)
        if i is None:
            same = "identical" if len(plain) == len(graph) else f"same until one stops at {min(len(plain), len(graph))}"
            lines.append(f"| {p[:32]} | {same} | - | - | - | {median:.2f} | {agree} |")
            print(lines[-1], flush=True)
            continue
        a, b = plain[i], graph[i]
        gap = (scores[i, a] - scores[i, b]).item()
        lines.append(f"| {p[:32]} | {i + 1} of {len(plain)} | {tok.decode([a])!r} | {tok.decode([b])!r} | "
                     f"{gap:.3f} | {median:.2f} | {agree} |")
        print(lines[-1], flush=True)
    lines += ["", "Gap = how much higher the plain path's choice scored than the graph path's choice, in logits. "
              "Median gap = the usual distance between the model's first and second choice over all positions. "
              "Half precision keeps about 3 significant digits, so scores near 20 are rounded in steps of about 0.016.", ""]
    print("\n".join(lines[-3:]))
    out = Path(f"benchmarks/divergence_{name}{result_suffix('cuda', args.dtype)}.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
