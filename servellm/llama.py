"""Llama-style transformer (SmolLM2, Llama 3 and similar), written from scratch.

What changes from GPT-2, and why:
  RMSNorm  - a simpler LayerNorm: only rescales (no mean subtraction, no bias). Cheaper.
  RoPE     - position is encoded by ROTATING q and k instead of adding a position vector,
             so attention scores depend on how far apart two tokens are.
  SwiGLU   - the MLP gets a gate: down(silu(gate(x)) * up(x)).
  GQA      - fewer key/value heads than query heads; several query heads share one K/V
             head. The KV cache shrinks by the same factor (e.g. 3 query heads per KV head
             = a 3x smaller cache), which matters a lot when serving many users.
  No biases, and separate q/k/v projections.

Module names match Hugging Face's checkpoint keys (model.layers.0.self_attn.q_proj...).
"""
import json
import warnings
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from . import kernels
from .cache import DenseContext


@dataclass
class LlamaConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    tie_word_embeddings: bool = False
    head_dim: int | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path) -> "LlamaConfig":
        raw = json.loads(Path(path).read_text())
        raw.setdefault("num_key_value_heads", raw["num_attention_heads"])
        if raw.get("rope_scaling"):
            warnings.warn("rope_scaling is not implemented yet; long contexts may differ from Hugging Face")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        if kernels.available(x):                                       # Week 8: fused Triton kernel
            return kernels.rmsnorm(x, self.weight, self.eps)
        dtype = x.dtype
        x = x.float()                                                  # do the maths in fp32
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)  # divide by root-mean-square
        return self.weight * x.to(dtype)


def rope_tables(pos, head_dim, theta, dtype):
    """cos/sin tables for rotary embeddings.  pos: [B, T]  ->  each [B, 1, T, D]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=pos.device).float() / head_dim))
    angles = pos[..., None].float() * inv_freq          # [B, T, D/2]: one rotation speed per pair
    angles = torch.cat([angles, angles], dim=-1)        # [B, T, D]
    return angles.cos()[:, None].to(dtype), angles.sin()[:, None].to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """Rotates each pair of numbers in x by an angle that grows with the token's position."""
    return x * cos + rotate_half(x) * sin


class LlamaAttention(nn.Module):
    def __init__(self, cfg: LlamaConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.n_rep = self.n_head // self.n_kv          # query heads per K/V head
        self.head_dim = cfg.head_dim
        D, C = cfg.head_dim, cfg.hidden_size
        self.q_proj = nn.Linear(C, self.n_head * D, bias=False)
        self.k_proj = nn.Linear(C, self.n_kv * D, bias=False)
        self.v_proj = nn.Linear(C, self.n_kv * D, bias=False)
        self.o_proj = nn.Linear(self.n_head * D, C, bias=False)

    def forward(self, x, cos, sin, ctx):
        B, T, _ = x.shape
        D = self.head_dim
        q = self.q_proj(x).view(B, T, self.n_head, D).transpose(1, 2)   # [B, H, T, D]
        k = self.k_proj(x).view(B, T, self.n_kv, D).transpose(1, 2)     # [B, KV, T, D]
        v = self.v_proj(x).view(B, T, self.n_kv, D).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)          # only q and k carry position
        out = ctx.attend(self.layer_idx, q, k, v)                        # cache stores the SMALL K/V
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_head * D)
        return self.o_proj(out)


class LlamaMLP(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_proj(x), self.up_proj(x)
        act = kernels.silu_mul(gate, up) if kernels.available(gate) else F.silu(gate) * up   # SwiGLU
        return self.down_proj(act)


class LlamaLayer(nn.Module):
    def __init__(self, cfg: LlamaConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = LlamaAttention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = LlamaMLP(cfg)

    def forward(self, x, cos, sin, ctx):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, ctx)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class LlamaBody(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([LlamaLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Llama(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.max_len = cfg.max_position_embeddings
        self.n_layer = cfg.num_hidden_layers
        self.n_kv_heads, self.head_dim = cfg.num_key_value_heads, cfg.head_dim
        self.model = LlamaBody(cfg)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def hidden(self, idx, ctx):
        pos = ctx.positions
        if getattr(ctx, "check_length", True) and pos.max().item() >= self.max_len:   # see model.py
            raise ValueError(f"Text too long: this model reads at most {self.max_len} tokens")
        x = self.model.embed_tokens(idx)                 # no position vector added: RoPE handles it
        cos, sin = rope_tables(pos, self.cfg.head_dim, self.cfg.rope_theta, x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin, ctx)
        return self.model.norm(x)

    def logits(self, h):
        out_w = self.model.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return h @ out_w.T

    def forward(self, idx, cache=None, valid=None, ctx=None):
        ctx = ctx if ctx is not None else DenseContext(idx, cache, valid)
        return self.logits(self.hidden(idx, ctx))


def load_llama(path, dtype=torch.float32) -> Llama:
    path = Path(path)
    cfg = LlamaConfig.from_json(path / "config.json")
    model = Llama(cfg)
    ours = model.state_dict()
    loaded = set()
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {path}")
    for f in files:
        for name, tensor in load_file(str(f)).items():
            if "rotary_emb.inv_freq" in name:
                continue                                   # some checkpoints save the RoPE table
            if name == "lm_head.weight" and cfg.tie_word_embeddings:
                continue
            if name not in ours:
                raise KeyError(f"Checkpoint has a weight your model doesn't: {name}")
            if tensor.shape != ours[name].shape:
                raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} vs model {tuple(ours[name].shape)}")
            with torch.no_grad():
                ours[name].copy_(tensor)
            loaded.add(name)
    missing = set(ours) - loaded
    if missing:
        raise KeyError(f"Your model has weights the checkpoint didn't fill: {sorted(missing)[:5]}...")
    return model.to(dtype).eval()
