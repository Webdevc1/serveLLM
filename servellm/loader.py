"""Loads any supported model folder: reads config.json and picks the right architecture."""
import json
from pathlib import Path

import torch

from .llama import load_llama
from .weights import load_gpt2

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def load_model(path="weights/gpt2", dtype=torch.float32, device="cpu", quantize=None):
    """quantize: None, 8 or 4 (weight-only, see quant.py)."""
    if isinstance(dtype, str):
        dtype = DTYPES[dtype]
    model_type = json.loads((Path(path) / "config.json").read_text()).get("model_type")
    if model_type == "gpt2":
        model = load_gpt2(path, dtype)[0]
    elif model_type == "llama":
        model = load_llama(path, dtype)
    else:
        raise ValueError(f"Unsupported model_type {model_type!r} (supported: gpt2, llama)")
    if quantize:
        from .quant import quantize_model
        quantize_model(model, bits=quantize)
    return model.to(device)
