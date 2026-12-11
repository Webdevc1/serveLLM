"""Pieces every model shares: the KV cache, token positions, masks, and attention itself.

Models never do attention maths themselves. They make q, k, v and hand them to a
"context" object:
  - DenseContext (here): a normal contiguous cache. Used by generate(), tests, speculative decoding.
  - PagedContext (engine/paged_cache.py): the paged cache the serving engine uses (Week 6).
That one design choice lets the same model code run in both worlds.

Batching means several prompts of different lengths run together. Shorter prompts are
LEFT-padded so they all end in the same column. Padding gets no position number, and
attention never looks at it.
"""
import math

import torch
import torch.nn.functional as F

from . import kernels


class KVCache:
    """Remembers every layer's keys and values, so earlier tokens are never recomputed."""

    def __init__(self, n_layer: int):
        self.k = [None] * n_layer   # per layer: [B, KV heads, tokens so far, D]
        self.v = [None] * n_layer
        self.valid = None           # [B, tokens so far]: True = real token, False = padding
        self.next_pos = None        # [B]: position number the next real token gets

    @property
    def length(self) -> int:
        return 0 if self.valid is None else self.valid.shape[1]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """Append this step's keys/values and return ALL of them for this layer."""
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v

    def truncate(self, n: int):
        """Forget everything after the first n tokens (speculative decoding rolls back rejected guesses)."""
        for i in range(len(self.k)):
            if self.k[i] is not None:
                self.k[i], self.v[i] = self.k[i][:, :, :n], self.v[i][:, :, :n]
        if self.valid is not None:
            self.valid = self.valid[:, :n]
            self.next_pos = self.valid.long().sum(dim=1)


def prepare_step(idx, cache=None, valid=None):
    """Works out where each new token sits, and which keys attention may use.

    idx: [B, T] new tokens.  valid: [B, T], False marks padding (default: all real).
    Returns pos [B, T] and key_valid [B, P + T].
    """
    B, T = idx.shape
    if valid is None:
        valid = torch.ones(B, T, dtype=torch.bool, device=idx.device)
    base = torch.zeros(B, dtype=torch.long, device=idx.device)
    if cache is not None and cache.next_pos is not None:
        base = cache.next_pos
    pos = (base[:, None] + valid.long().cumsum(dim=1) - 1).clamp(min=0)  # padding doesn't count
    if cache is None:
        return pos, valid
    cache.next_pos = base + valid.long().sum(dim=1)
    cache.valid = valid if cache.valid is None else torch.cat([cache.valid, valid], dim=1)
    return pos, cache.valid


def blocked_mask(T: int, key_valid: torch.Tensor) -> torch.Tensor:
    """True where attention is NOT allowed: future tokens and padding.  Shape [B, 1, T, P + T]."""
    L = key_valid.shape[1]
    P = L - T
    dev = key_valid.device
    future = torch.triu(torch.ones(T, L, dtype=torch.bool, device=dev), diagonal=P + 1)
    blocked = future.unsqueeze(0) | ~key_valid[:, None, :]
    i = torch.arange(T, device=dev)
    blocked[:, i, P + i] = False   # a token may always see itself, so padding rows never end up all -inf
    return blocked.unsqueeze(1)


def dense_attention(q, k, v, blocked=None):
    """softmax(q·kᵀ / √D)·v.   q: [B, H, T, D]   k, v: [B, KV, L, D]   blocked: True = not allowed."""
    n_rep = q.shape[1] // k.shape[1]
    if n_rep > 1:                                                     # grouped-query attention:
        k = k.repeat_interleave(n_rep, dim=1)                         # each K/V head serves n_rep
        v = v.repeat_interleave(n_rep, dim=1)                         # query heads
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])       # step 3: score every pair
    if blocked is not None:
        scores = scores.masked_fill(blocked, float("-inf"))           # step 4: no future, no padding
    return F.softmax(scores.float(), dim=-1).to(q.dtype) @ v          # step 5: percentages, blend values


class DenseContext:
    """Attention over a normal contiguous KV cache (or no cache at all)."""

    def __init__(self, idx, cache=None, valid=None):
        T = idx.shape[1]
        self.cache = cache
        self.positions, key_valid = prepare_step(idx, cache, valid)
        self.blocked = blocked_mask(T, key_valid)
        # No earlier tokens and no padding: plain causal attention, which the Triton kernel handles.
        self.plain_causal = key_valid.shape[1] == T and bool(key_valid.all())

    def attend(self, layer, q, k, v):
        if self.cache is not None:
            k, v = self.cache.update(layer, k, v)
        if self.plain_causal and kernels.attention_ok(q):
            return kernels.flash_attention(q, k, v)
        return dense_attention(q, k, v, self.blocked)
