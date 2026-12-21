"""GPT-2 written from scratch.

Shape names: B = batch, T = new tokens, C = 768, H = 12 heads, D = 64 per head.
Module names match Hugging Face's checkpoint keys, so weights.py loads them directly.

Every model in ServeLLM has the same interface, which the rest of the engine relies on:
  hidden(idx, ctx) -> hidden states      logits(h) -> scores over the vocabulary
  forward(idx, cache=None, valid=None)   max_len, n_layer, n_kv_heads, head_dim
"""
import torch.nn as nn
import torch.nn.functional as F

from .cache import DenseContext, KVCache  # noqa: F401  (KVCache re-exported for older code)
from .config import GPT2Config


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPT2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # makes Q, K and V in one go: C -> 3C
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)      # mixes the heads back together

    def forward(self, x, ctx):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)                        # 1. queries, keys, values
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # 2. split into 12 heads
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   #    [B, H, T, D]
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        out = ctx.attend(self.layer_idx, q, k, v)                       # 3-5. cache, scores, mask, blend
        out = out.transpose(1, 2).contiguous().view(B, T, C)            # 6. join the heads
        return self.c_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)    # C -> 4C
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)  # 4C -> C

    def forward(self, x):
        x = self.c_fc(x)                     # expand:   768 -> 3072
        x = F.gelu(x, approximate="tanh")    # GPT-2's GELU (tanh version, to match exactly)
        return self.c_proj(x)                # shrink:   3072 -> 768


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config, layer_idx: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.mlp = MLP(cfg)

    def forward(self, x, ctx):
        x = x + self.attn(self.ln_1(x), ctx)   # attention, then add back what came in
        x = x + self.mlp(self.ln_2(x))         # MLP, then add back again
        return x


class GPT2(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.cfg = cfg
        self.max_len, self.n_layer = cfg.n_positions, cfg.n_layer
        self.n_kv_heads, self.head_dim = cfg.n_head, cfg.head_dim
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)   # token id  -> 768 numbers
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)  # position  -> 768 numbers
        self.h = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)

    def hidden(self, idx, ctx):
        pos = ctx.positions
        # (A CUDA-graph context sets check_length = False: .item() would stop the capture, and
        # GraphedDecoder has already checked the length on the CPU.)
        if getattr(ctx, "check_length", True) and pos.max().item() >= self.max_len:
            raise ValueError(f"Text too long: GPT-2 reads at most {self.max_len} tokens")
        x = self.wte(idx) + self.wpe(pos)     # what each token is + where it sits
        for block in self.h:
            x = block(x, ctx)
        return self.ln_f(x)

    def logits(self, h):
        return h @ self.wte.weight.T          # tied output layer: reuses the token embeddings

    def forward(self, idx, cache=None, valid=None, ctx=None):
        ctx = ctx if ctx is not None else DenseContext(idx, cache, valid)
        return self.logits(self.hidden(idx, ctx))
