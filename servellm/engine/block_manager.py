"""Paged KV memory management (Week 6) and prefix caching (Week 9).

The KV cache is cut into blocks of `block_size` tokens. A sequence owns a list of blocks
(its block table), like a process owns pages of RAM. Blocks are handed out as a sequence
grows, so memory is never reserved for tokens that may never be generated, and nothing
needs to be contiguous.

Prefix caching: a full block is identified by a hash of (hash of the previous block, its
tokens), so equal hashes mean equal prefixes. A new request whose prompt starts the same
way (a shared system prompt, say) reuses those blocks instead of recomputing them.
Blocks nobody uses stay in the cache, evicted oldest-first only when memory is needed.
"""
from collections import OrderedDict


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, prefix_caching: bool = True):
        self.num_blocks, self.block_size, self.prefix_caching = num_blocks, block_size, prefix_caching
        self.ref = [0] * num_blocks                     # how many sequences use each block
        self.block_hash = [None] * num_blocks
        self.free = OrderedDict.fromkeys(range(num_blocks))   # unused blocks, oldest-freed first
        self.hash_to_block = {}
        self.prompt_tokens = 0                          # for the prefix-cache hit rate
        self.cached_tokens = 0

    @property
    def num_free(self) -> int:
        return len(self.free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self.free)

    def blocks_needed(self, n_tokens: int) -> int:
        return cdiv(n_tokens, self.block_size)

    def _take(self) -> int:
        bid, _ = self.free.popitem(last=False)
        h = self.block_hash[bid]
        if h is not None:                               # evict its old cached contents
            if self.hash_to_block.get(h) == bid:
                del self.hash_to_block[h]
            self.block_hash[bid] = None
        self.ref[bid] = 1
        return bid

    def allocate(self, seq):
        """Gives a waiting sequence blocks for all its tokens, reusing cached prefix blocks.

        Returns how many tokens are already computed (from the cache), or None if memory is short.
        """
        bs, tokens = self.block_size, seq.tokens
        table, hashes, parent = [], [], None
        if self.prefix_caching:
            for i in range((len(tokens) - 1) // bs):   # leave >= 1 token to compute: we need its logits
                h = hash((parent, tuple(tokens[i * bs:(i + 1) * bs])))
                bid = self.hash_to_block.get(h)
                if bid is None:
                    break
                if self.ref[bid] == 0:
                    del self.free[bid]                  # revive a cached block nobody was using
                self.ref[bid] += 1
                table.append(bid)
                hashes.append(h)
                parent = h
        need = self.blocks_needed(len(tokens)) - len(table)
        if need > len(self.free):
            self.release(table)
            return None
        table += [self._take() for _ in range(need)]
        seq.block_table, seq.block_hashes = table, hashes
        self.prompt_tokens += len(tokens)
        self.cached_tokens += len(hashes) * bs
        return len(hashes) * bs

    def ensure_capacity(self, seq, n_tokens: int) -> bool:
        """Grows a sequence's block table to hold n_tokens. False if memory ran out."""
        while len(seq.block_table) < self.blocks_needed(n_tokens):
            if not self.free:
                return False
            seq.block_table.append(self._take())
        return True

    def release(self, table):
        for bid in reversed(table):                     # the tail is least likely to be shared,
            self.ref[bid] -= 1                          # so it is evicted first
            if self.ref[bid] == 0:
                self.free[bid] = None

    def register_full_blocks(self, seq):
        """After a step, hash any blocks that just became full so later requests can reuse them."""
        bs = self.block_size
        n_full = seq.num_computed // bs
        if n_full <= len(seq.block_hashes):
            return
        tokens = seq.tokens
        parent = seq.block_hashes[-1] if seq.block_hashes else None
        for i in range(len(seq.block_hashes), n_full):
            h = hash((parent, tuple(tokens[i * bs:(i + 1) * bs])))
            seq.block_hashes.append(h)
            parent = h
            bid = seq.block_table[i]
            if self.prefix_caching and h not in self.hash_to_block and self.block_hash[bid] is None:
                self.hash_to_block[h] = bid
                self.block_hash[bid] = h

    def hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0
