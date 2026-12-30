"""Loads any supported model folder: reads config.json and picks the right architecture."""
import json
from pathlib import Path

import torch

from .llama import load_llama
from .weights import load_gpt2

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
SHORT = {"float32": "", "float16": "_fp16", "bfloat16": "_bf16"}


def result_suffix(device: str, dtype: str = "float32") -> str:
    """File-name suffix for benchmark results, so runs never overwrite each other:
    CPU float32 -> '', GPU -> '_cuda', half precision adds '_fp16' / '_bf16'."""
    return ("" if device == "cpu" else "_" + device.split(":")[0]) + SHORT[dtype]


def load_model(path="weights/gpt2", dtype=torch.float32, device="cpu", quantize=None):
    """quantize: None, 8 or 4 (weight-only, see quant.py)."""
    if isinstance(dtype, str):
        dtype = DTYPES[dtype]
    model_type = json.loads((Path(path) / "config.json").read_text()).get("model_type")
    if model_type == "gpt2":
        model = load_gpt2(path, dtype)[0]
    elif model_type in ("llama", "qwen3"):
        model = load_llama(path, dtype, "cpu" if quantize else device)     # quantizing happens on the CPU first
    else:
        raise ValueError(f"Unsupported model_type {model_type!r} (supported: gpt2, llama, qwen3)")
    if quantize:
        from .quant import quantize_model
        quantize_model(model, bits=quantize)
    return model.to(device)
