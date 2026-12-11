"""The physical paged KV memory, and attention that reads it (Week 6).

All sequences in a step are flattened into ONE row of tokens (no padding at all). Each
token's keys/values are written to its slot (block * block_size + offset); then each
sequence gathers its own blocks and attends over them.

This is the readable PyTorch version: a Python loop over sequences. vLLM does the same
thing inside one GPU kernel (PagedAttention).
"""
import torch

from ..cache import dense_attention


class PagedKVCache:
    def __init__(self, n_layer, num_blocks, block_size, n_kv_heads, head_dim, dtype, device):
        shape = (num_blocks, n_kv_heads, block_size, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.block_size = block_size

    @staticmethod
    def bytes_per_block(n_layer, block_size, n_kv_heads, head_dim, dtype) -> int:
        return 2 * n_layer * n_kv_heads * block_size * head_dim * torch.tensor([], dtype=dtype).element_size()

    def write(self, layer, k, v, slots):
        """k, v: [KV, N, D] for N new tokens.  slots: [N] physical positions."""
        blocks, offsets = slots // self.block_size, slots % self.block_size
        self.k[layer][blocks, :, offsets] = k.transpose(0, 1)
        self.v[layer][blocks, :, offsets] = v.transpose(0, 1)

    def gather(self, layer, table, length):
        """One sequence's keys/values, in order: each [KV, length, D]."""
        k, v = self.k[layer][table], self.v[layer][table]           # [n_blocks, KV, bs, D]
        KV, D = k.shape[1], k.shape[3]
        k = k.transpose(0, 1).reshape(KV, -1, D)[:, :length]
        v = v.transpose(0, 1).reshape(KV, -1, D)[:, :length]
        return k, v


class PagedContext:
    """Attention context for one engine step. seqs: list of (q_start, q_len, ctx_len, block_table)."""

    def __init__(self, kv: PagedKVCache, positions, slots, seqs):
        self.kv, self.positions, self.slots, self.seqs = kv, positions, slots, seqs

    def attend(self, layer, q, k, v):
        # q: [1, H, N, D]   k, v: [1, KV, N, D]  (N = all new tokens of all sequences)
        self.kv.write(layer, k[0], v[0], self.slots)
        out = torch.empty_like(q)
        for q_start, q_len, ctx_len, table in self.seqs:
            keys, values = self.kv.gather(layer, table, ctx_len)
            q_seq = q[:, :, q_start:q_start + q_len]
            # new token j sits at position ctx_len - q_len + j and may see keys up to there
            blocked = torch.triu(torch.ones(q_len, ctx_len, dtype=torch.bool, device=q.device),
                                 diagonal=ctx_len - q_len + 1)
            out[:, :, q_start:q_start + q_len] = dense_attention(q_seq, keys[None], values[None], blocked)
        return out
