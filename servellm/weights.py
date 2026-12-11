"""Loads Hugging Face's GPT-2 weights into your from-scratch model."""
from pathlib import Path

import torch
from safetensors.torch import load_file

from .config import GPT2Config
from .model import GPT2

# Hugging Face stores these four as "Conv1D" weights shaped [in, out].
# nn.Linear stores [out, in], so they must be transposed. (Trap #1.)
CONV1D_WEIGHTS = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)


def load_gpt2(weights_dir="weights/gpt2", dtype=torch.float32):
    weights_dir = Path(weights_dir)
    cfg = GPT2Config.from_json(weights_dir / "config.json")
    model = GPT2(cfg)
    ours = model.state_dict()
    loaded = set()

    for name, tensor in load_file(str(weights_dir / "model.safetensors")).items():
        name = name.removeprefix("transformer.")
        # Skip things that aren't real weights: saved causal masks, and the output
        # layer, which reuses wte (tied weights, trap #3).
        if name.endswith((".attn.bias", ".attn.masked_bias")) or name == "lm_head.weight":
            continue
        if name not in ours:
            raise KeyError(f"Checkpoint has a weight your model doesn't: {name}")
        if name.endswith(CONV1D_WEIGHTS):
            tensor = tensor.t()
        if tensor.shape != ours[name].shape:
            raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} vs model {tuple(ours[name].shape)}")
        with torch.no_grad():
            ours[name].copy_(tensor)
        loaded.add(name)

    missing = set(ours) - loaded
    if missing:
        raise KeyError(f"Your model has weights the checkpoint didn't fill: {sorted(missing)}")
    return model.to(dtype).eval(), cfg
