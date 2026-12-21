"""Week 7: memory, speed and quality of fp32 vs int8 vs int4 weights.

  python eval_perplexity.py --model weights/gpt2 --bits 32 8 4
  python eval_perplexity.py --model weights/smollm2 --text-file my_text.txt

Perplexity = how surprised the model is by real text (WikiText-2 test set). Lower is better.
Good quantization keeps it within a few percent of fp32.
"""
import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from servellm.loader import load_model
from servellm.quant import model_size_mb
from servellm.tokenizer import Tokenizer


def load_text(text_file):
    if text_file:
        return Path(text_file).read_text(encoding="utf-8")
    import pandas as pd
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    return "\n\n".join(pd.read_parquet(path)["text"])


@torch.no_grad()
def perplexity(model, ids, window, device):
    nll, count = 0.0, 0
    for start in range(0, len(ids) - 1, window):
        chunk = ids[start:start + window + 1]
        if len(chunk) < 2:
            break
        x = torch.tensor([chunk[:-1]], device=device)
        y = torch.tensor(chunk[1:], device=device)
        nll += F.cross_entropy(model(x)[0].float(), y, reduction="sum").item()
        count += len(y)
    return math.exp(nll / count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/gpt2")
    ap.add_argument("--bits", type=int, nargs="+", default=[32, 8, 4])
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--text-file", default=None)
    args = ap.parse_args()

    ids = Tokenizer(args.model).encode(load_text(args.text_file))[:args.max_tokens]
    rows = ["| Weights | Model size (MB) | Perplexity | Change vs fp32 | Eval speed (tokens/s) |",
            "| --- | --- | --- | --- | --- |"]
    base = None
    for bits in args.bits:
        model = load_model(args.model, device=args.device, quantize=None if bits == 32 else bits)
        window = min(args.window, model.max_len - 1)
        t0 = perf_counter()
        ppl = perplexity(model, ids, window, args.device)
        dt = perf_counter() - t0
        base = base or ppl
        label = "fp32" if bits == 32 else f"int{bits}"
        rows.append(f"| {label} | {model_size_mb(model):.0f} | {ppl:.2f} | {(ppl / base - 1) * 100:+.1f}% | {len(ids) / dt:.0f} |")
        print(rows[-1], flush=True)
        del model

    name = Path(args.model).name
    report = "\n".join([f"# Quantization: {name}", "", f"Perplexity on {len(ids):,} tokens of "
                        f"{'WikiText-2 (test)' if not args.text_file else args.text_file}, window {args.window}.", "",
                        *rows, "", "Weight-only quantization saves memory; the dequantize step costs time on CPU.", ""])
    Path("benchmarks").mkdir(exist_ok=True)
    suffix = "" if args.device == "cpu" else "_" + args.device.split(":")[0]   # GPU results get their own file
    Path(f"benchmarks/quantization_{name}{suffix}.md").write_text(report)
    print(f"\nSaved benchmarks/quantization_{name}{suffix}.md")


if __name__ == "__main__":
    main()
