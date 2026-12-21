"""Week 10: head-to-head with Hugging Face transformers on the same model and hardware.

  python compare_hf.py --model weights/smollm2 --tokens 128
For vLLM and llama.cpp, see docs/COMPARISON.md (vLLM needs Linux, e.g. a Kaggle notebook).
"""
import argparse
from pathlib import Path
from time import perf_counter

import torch

from servellm.generation import stream
from servellm.loader import DTYPES, load_model, result_suffix
from servellm.tokenizer import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/gpt2")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=list(DTYPES))
    ap.add_argument("--prompt", default="The history of the Indian railways began")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM

    ids = torch.tensor([Tokenizer(args.model).encode(args.prompt)]).to(args.device)
    ours = load_model(args.model, dtype=args.dtype, device=args.device)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPES[args.dtype]).to(args.device).eval()

    def run_ours(n):
        return [t.item() for t in stream(ours, ids, n)]

    def run_ours_graph(n):
        return [t.item() for t in stream(ours, ids, n, cuda_graph=True)]

    def run_hf(n):
        with torch.no_grad():
            out = hf.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
        return out[0, ids.shape[1]:].tolist()

    results = {}
    engines = [("ServeLLM", run_ours), ("Hugging Face transformers", run_hf)]
    if args.device.startswith("cuda"):
        engines.insert(1, ("ServeLLM + CUDA graphs", run_ours_graph))
    for name, fn in engines:
        fn(args.tokens if fn is run_ours_graph else 4)  # warm-up (the graph one records its graph here)
        t0 = perf_counter()
        results[name] = (fn(args.tokens), perf_counter() - t0)
    hf_tokens = results["Hugging Face transformers"][0]
    same = all(toks == hf_tokens for toks, _ in results.values())
    rows = ["| Engine | Time (s) | Tokens/s |", "| --- | --- | --- |"]
    for name, (_, t) in results.items():
        rows.append(f"| {name} | {t:.2f} | {args.tokens / t:.1f} |")
    for r in rows:
        print(r)
    print(f"Identical tokens: {same}")
    name = Path(args.model).name
    report = "\n".join([f"# ServeLLM vs Hugging Face: {name}", "", f"Batch 1, greedy, {args.tokens} new tokens, "
                        f"{args.dtype} on {args.device}.", "", *rows, "", f"Identical tokens: **{same}**", ""])
    Path("benchmarks").mkdir(exist_ok=True)
    suffix = result_suffix(args.device, args.dtype)          # GPU / half-precision results get their own file
    Path(f"benchmarks/vs_hf_{name}{suffix}.md").write_text(report)
    print(f"Saved benchmarks/vs_hf_{name}{suffix}.md")


if __name__ == "__main__":
    main()
