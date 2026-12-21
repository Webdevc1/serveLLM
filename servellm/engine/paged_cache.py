"""The physical paged KV memory, and attention that reads it (Week 6, batched in Week 14).

All sequences in a step are flattened into ONE row of tokens (no padding at all). Each
token's keys/values are written to its slot (block * block_size + offset); then each
sequence reads its own blocks and attends over them.

Two ways to attend:
  - A prompt chunk (several new tokens) needs its own causal mask, so those sequences are
    handled one at a time: gather the blocks, mask, attend.
  - A sequence adding ONE token (decoding) just attends over everything before it. All of
    those are done together in one batched call (Week 14): their block tables are padded to
    one width, every block is gathered in a single indexing op, and a length mask hides the
    padding. One call per layer instead of one per sequence: on a GPU, where each call costs
    a kernel launch, that is the difference between scaling with users and not.
On an NVIDIA GPU the batched call is a Triton kernel instead (Week 15, kernels.py):
PagedAttention, as in vLLM. It reads each sequence's blocks straight from the cache through
its block table, so there is no gathered copy and no work on padding at all.
"""
import torch

from .. import kernels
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

    def gather_batch(self, layer, tables):
        """Many sequences' keys/values at once. tables: [G, n_blocks] (padded) -> each [G, KV, n_blocks*bs, D]."""
        k, v = self.k[layer][tables], self.v[layer][tables]          # [G, n_blocks, KV, bs, D]
        G, nb, KV, bs, D = k.shape
        k = k.permute(0, 2, 1, 3, 4).reshape(G, KV, nb * bs, D)
        v = v.permute(0, 2, 1, 3, 4).reshape(G, KV, nb * bs, D)
        return k, v


class PagedContext:
    """Attention context for one engine step.

    seqs:   [(q_start, q_len, ctx_len, block_table tensor), ...] for sequences attended one at a
            time (prompt chunks: each needs its own causal mask).
    decode: None, or (rows, tables, lens) for sequences adding ONE token this step, attended
            together: rows [G] their places in the step's token row, tables [G, n_blocks] their
            block tables padded to one width, lens [G] how many tokens each one attends over.
    decode_only: every token in the step is a decode token, in order (rows = 0..G-1). Lets
            the step skip all indexing, and is what a CUDA graph of the step records.
    """

    check_length = False    # the engine already refuses and finishes sequences at the model's limit

    def __init__(self, kv: PagedKVCache, positions, slots, seqs, decode=None, decode_only=False):
        self.kv, self.positions, self.slots, self.seqs = kv, positions, slots, seqs
        self.decode, self.decode_only = decode, decode_only
        self._blocked = None

    def attend(self, layer, q, k, v):
        # q: [1, H, N, D]   k, v: [1, KV, N, D]  (N = all new tokens of all sequences)
        self.kv.write(layer, k[0], v[0], self.slots)
        if self.decode_only:
            return self._attend_decode(layer, q[0]).unsqueeze(0)
        out = torch.empty_like(q)
        for q_start, q_len, ctx_len, table in self.seqs:
            keys, values = self.kv.gather(layer, table, ctx_len)
            q_seq = q[:, :, q_start:q_start + q_len]
            # new token j sits at position ctx_len - q_len + j and may see keys up to there
            blocked = torch.triu(torch.ones(q_len, ctx_len, dtype=torch.bool, device=q.device),
                                 diagonal=ctx_len - q_len + 1)
            out[:, :, q_start:q_start + q_len] = dense_attention(q_seq, keys[None], values[None], blocked)
        if self.decode is not None:
            rows = self.decode[0]
            out[0][:, rows] = self._attend_decode(layer, q[0][:, rows])
        return out

    def _attend_decode(self, layer, q):
        """q: [H, G, D], one new token per sequence  ->  [H, G, D]."""
        _, tables, lens = self.decode
        if kernels.paged_ok(q, self.kv.block_size):                      # GPU: the PagedAttention kernel
            out = kernels.paged_decode_attention(q.transpose(0, 1), self.kv.k[layer], self.kv.v[layer],
                                                 tables, lens)          # [G, H, D]
            return out.transpose(0, 1)
        keys, values = self.kv.gather_batch(layer, tables)               # [G, KV, L, D]
        if self._blocked is None:                                        # same for every layer
            L = keys.shape[2]
            self._blocked = (torch.arange(L, device=q.device)[None, :] >= lens[:, None])[:, None, None, :]
        out = dense_attention(q.transpose(0, 1).unsqueeze(2), keys, values, self._blocked)   # [G, H, 1, D]
        return out[:, :, 0].transpose(0, 1)
