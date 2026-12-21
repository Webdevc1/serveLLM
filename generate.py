"""Generates text, printing each piece as it arrives.

  python generate.py "The capital of India is"
  python generate.py "Explain gravity in one sentence." --model weights/smollm2 --chat
  python generate.py "Once upon a time" --temperature 0.8 --top-p 0.9 --tokens 80
  python generate.py "Priya, 24, data analyst from Pune" --model weights/smollm2 --chat --json-schema examples/person.json
  python generate.py "Explain gravity." --model weights/smollm2 --chat --device cuda --cuda-graph
"""
import argparse
import json

import torch

from servellm.generation import stream
from servellm.loader import load_model
from servellm.structured import make_constraint
from servellm.tokenizer import Detokenizer, Tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--model", default="weights/gpt2")
    parser.add_argument("--chat", action="store_true", help="wrap the prompt as a chat message")
    parser.add_argument("--tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true", help="disable the KV cache (slow)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--quantize", type=int, choices=[8, 4], default=None)
    parser.add_argument("--json", action="store_true", help="force the reply to be a JSON object")
    parser.add_argument("--json-schema", default=None, help="force the reply to match this JSON schema file")
    parser.add_argument("--cuda-graph", action="store_true", help="replay each decode step as a CUDA graph (GPU)")
    args = parser.parse_args()

    tok = Tokenizer(args.model)
    model = load_model(args.model, dtype=args.dtype, device=args.device, quantize=args.quantize)
    constraint, messages = None, [{"role": "user", "content": args.prompt}]
    if args.json or args.json_schema:
        schema = json.load(open(args.json_schema, encoding="utf-8")) if args.json_schema else None
        constraint = make_constraint(schema, tok)
        hint = "Reply with JSON only." + (f" Match this JSON schema: {json.dumps(schema)}" if schema else "")
        messages = [{"role": "system", "content": hint}] + messages
    text = tok.format_chat(messages) if args.chat else args.prompt
    generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    detok = Detokenizer(tok)

    print(args.prompt if not args.chat else f"> {args.prompt}\n", end="", flush=True)
    for next_id in stream(model, torch.tensor([tok.encode(text)]), args.tokens, temperature=args.temperature,
                          top_k=args.top_k, top_p=args.top_p, use_cache=not args.no_cache,
                          generator=generator, eos_id=tok.eos_id if args.chat else None, constraint=constraint,
                          cuda_graph=args.cuda_graph):
        print(detok.push(next_id.item()), end="", flush=True)
    print()


if __name__ == "__main__":
    main()
