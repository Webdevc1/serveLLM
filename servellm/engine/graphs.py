"""Week 14: CUDA graphs for the serving engine's decode steps.

Week 13 recorded single-request decoding. The engine is harder: every step has a different
set of sequences, each with its own length and block table. vLLM's answer, used here too:

  - Only DECODE-ONLY steps are recorded (every sequence adds one token). Steps with prompt
    chunks run normally; with continuous batching most steps are decode-only anyway.
  - The batch is padded up to a fixed size (1, 2, 4, ... 64) and the block tables to a fixed
    width (4, 8, 16, ... blocks), and one graph is recorded per (batch size, width).
  - Each step's inputs (token ids, positions, cache slots, context lengths, block tables) are
    packed into ONE integer tensor, copied to the GPU in one go, and the graph is replayed.
  - Padding rows must not touch real data: they write into a spare "trash" block that the
    block manager never hands out, and attend only to it.

All graphs share one memory pool: they never run at the same time, and each one's output is
read before the next replays, so their scratch memory can overlap.
"""
import torch

from .. import kernels
from .paged_cache import PagedContext, PagedKVCache

BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
MIN_BLOCKS = 4


class _Graph:
    def __init__(self, graph, inp, logits):
        self.graph, self.inp, self.logits = graph, inp, logits


class DecodeGraphs:
    """Recorded decode steps for one engine.

    kv:         the engine's paged cache, with one extra block at index `trash` for padding.
    max_blocks: widest block table a graph covers; longer sequences run without a graph.
    """

    def __init__(self, model, kv: PagedKVCache, trash: int, max_blocks: int, warmup: int = 2):
        p = next(p for p in model.parameters() if p.is_floating_point())
        if not p.is_cuda:
            raise ValueError("CUDA graphs need the model on an NVIDIA GPU (--device cuda)")
        self.model, self.kv, self.trash, self.max_blocks = model, kv, trash, max_blocks
        self.device, self.warmup = p.device, warmup
        self.bs = kv.block_size
        # With the PagedAttention kernel, work depends on each sequence's real length, not on the
        # table width, so one width (the widest) per batch size is enough: 7 graphs, not 35.
        probe = torch.empty(1, 1, model.head_dim, dtype=p.dtype, device=p.device)
        self.fixed_width = kernels.paged_ok(probe, self.bs)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self.replays = 0

    # ---- sizes ----
    def width(self, n_blocks: int) -> int:
        if self.fixed_width:
            return self.max_blocks
        w = MIN_BLOCKS
        while w < n_blocks:
            w *= 2
        return min(w, self.max_blocks)

    def fits(self, n_seqs: int, n_blocks: int) -> bool:
        return n_seqs <= BATCH_SIZES[-1] and n_blocks <= self.max_blocks

    def _pad_row(self, width):
        # token 0 at position 0, written to the trash block's first slot, attending only to it
        return [0, 0, self.trash * self.bs, 1] + [self.trash] * width

    # ---- recording ----
    @torch.no_grad()
    def capture(self, batch: int, width: int):
        if (batch, width) in self.graphs:
            return
        inp = torch.tensor([self._pad_row(width)] * batch, dtype=torch.long, device=self.device)
        rows = torch.arange(batch, device=self.device)

        def step():
            ctx = PagedContext(self.kv, inp[:, 1][None], inp[:, 2], [],
                               decode=(rows, inp[:, 4:], inp[:, 3]), decode_only=True)
            h = self.model.hidden(inp[:, 0][None], ctx)                  # [1, batch, C]
            return self.model.logits(h[0]).float()                       # [batch, vocab]

        side = torch.cuda.Stream(self.device)                            # warm up off the main stream
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(self.warmup):
                step()
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            logits = step()
        self.graphs[(batch, width)] = _Graph(graph, inp, logits)

    def capture_all(self, max_seqs: int, max_blocks: int | None = None):
        """Record every graph a workload of up to max_seqs sequences can need, up front (like a
        server warming up), so no request waits for a recording. Largest first, so the shared
        memory pool is sized once."""
        top = next((b for b in BATCH_SIZES if b >= max_seqs), BATCH_SIZES[-1])
        widths, w = [], MIN_BLOCKS
        limit = self.max_blocks if max_blocks is None else min(max_blocks, self.max_blocks)
        while not self.fixed_width:
            widths.append(min(w, self.max_blocks))
            if w >= limit:
                break
            w *= 2
        if self.fixed_width:
            widths = [self.max_blocks]
        for batch in reversed([b for b in BATCH_SIZES if b <= top]):
            for width in reversed(widths):
                self.capture(batch, width)

    # ---- running ----
    def run(self, ids, positions, slots, tables, lens):
        """One decode-only step for G sequences (Python lists). Returns logits [G, vocab]: a buffer
        that the next replay overwrites."""
        G = len(ids)
        batch = next(b for b in BATCH_SIZES if b >= G)
        width = self.width(max(len(t) for t in tables))
        if (batch, width) not in self.graphs:
            self.capture(batch, width)
        g = self.graphs[(batch, width)]
        packed = [[i, p, s, n] + t + [self.trash] * (width - len(t))
                  for i, p, s, n, t in zip(ids, positions, slots, lens, tables)]
        packed += [self._pad_row(width)] * (batch - G)
        g.inp.copy_(torch.tensor(packed, dtype=torch.long))                 # one host-to-device copy
        g.graph.replay()
        self.replays += 1
        return g.logits[:G]
