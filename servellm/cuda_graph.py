"""Week 13: CUDA graphs for decoding.

Why: at batch size 1 a decode step is hundreds of tiny GPU kernels (a dozen or so per layer,
12 layers for GPT-2, 32 for SmolLM2-360M). The GPU finishes each one in microseconds and then
waits for Python to launch the next, so the step is limited by launch overhead, not by maths
or memory. On an RTX 4060 that held SmolLM2-360M to about 23 tokens/s.

A CUDA graph records the whole step once, every kernel with its arguments and memory
addresses, and replays it with ONE launch. The catch: a replay repeats exactly what was
recorded. Everything the step touches must stay at the same address with the same shape, and
the step can't make decisions on the CPU (no .item(), no Python branches on tensor values).
Three things change to make decoding fit that:

  1. StaticKVCache: allocated once at full size (B rows x L slots) instead of growing with
     torch.cat, so its address never changes. Slot i holds the token at position i.
  2. StaticContext: positions and the attention mask are computed ON the GPU from a `start`
     tensor, so the same recorded kernels serve every position. New keys/values are written
     into their slots with scatter_; slots after the current position are masked out.
  3. GraphedDecoder: inputs (token ids, start position) are copied into fixed buffers before
     each replay, and the logits come out of a fixed buffer.

The prompt (prefill) still runs normally, because its length varies; only the decode steps
are replayed. Rolling back (speculative decoding) is free: just move the position back, as
slots beyond the current position are masked and get overwritten later.
"""
import itertools
from collections import OrderedDict

import torch

from .cache import KVCache, dense_attention

BUCKET = 256          # cache lengths are rounded up to a multiple of this, so graphs get reused
MAX_DECODERS = 4      # captured decoders kept per model (each holds its own KV cache)


def weights_fingerprint(model) -> tuple:
    """Where every weight lives in memory. A graph replays with the addresses it recorded, so if
    any weight is replaced (say, by quantize_model), the graphs must be recorded again."""
    return tuple(t.data_ptr() for t in itertools.chain(model.parameters(), model.buffers()))


class DecoderCache(OrderedDict):
    """The decoders captured for one model. A copied model (copy.deepcopy) starts with none:
    CUDA graphs can't be copied, and they would point at the original's weights anyway."""

    def __deepcopy__(self, memo):
        return DecoderCache()


def bucket_len(n: int, limit: int) -> int:
    """Cache length for n tokens: rounded up to a multiple of BUCKET, at most the model's limit."""
    return min(limit, -(-n // BUCKET) * BUCKET)


class StaticKVCache:
    """Keys and values for `batch` rows of up to `max_len` tokens, allocated once."""

    def __init__(self, n_layer, batch, n_kv_heads, max_len, head_dim, dtype, device):
        shape = (batch, n_kv_heads, max_len, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layer)]
        self.batch, self.max_len = batch, max_len
        self.slots = torch.arange(max_len, device=device)       # 0 .. L-1, shared by every step

    def load(self, cache: KVCache):
        """Copy a normal (growing) cache into slots 0 .. length-1."""
        n = cache.length
        for layer in range(len(self.k)):
            self.k[layer][:, :, :n].copy_(cache.k[layer])
            self.v[layer][:, :, :n].copy_(cache.v[layer])


class StaticContext:
    """Attention for T new tokens per row at positions start .. start+T-1, over a StaticKVCache.

    start: [B, 1] long tensor on the GPU. Nothing here reads a tensor value on the CPU, so a
    model step using this context can be captured in a CUDA graph.
    """

    check_length = False      # positions stay on the GPU; GraphedDecoder checks lengths instead

    def __init__(self, cache: StaticKVCache, start: torch.Tensor, T: int):
        self.cache = cache
        self.positions = start + torch.arange(T, device=start.device)                 # [B, T]
        # Query t of a row may see slots 0 .. start + t. Everything after is blocked (True).
        self.blocked = (cache.slots[None, None, :] > self.positions[:, :, None]).unsqueeze(1)  # [B, 1, T, L]
        self._index = None

    def attend(self, layer, q, k, v):
        K, V = self.cache.k[layer], self.cache.v[layer]                  # [B, KV, L, D]
        if self._index is None:                                          # same slots for every layer
            B, KV, T, D = k.shape
            self._index = self.positions[:, None, :, None].expand(B, KV, T, D)
        K.scatter_(2, self._index, k)                                    # write this step's keys/values
        V.scatter_(2, self._index, v)
        return dense_attention(q, K, V, self.blocked)


class GraphedDecoder:
    """A model, a static KV cache for `batch` rows of up to `max_len` tokens, and one CUDA graph
    per step size T (T=1 for normal decoding; T=k+1 for a speculative verify step)."""

    def __init__(self, model, batch: int, max_len: int, step_sizes=(1,), warmup: int = 2):
        p = next(p for p in model.parameters() if p.is_floating_point())
        if not p.is_cuda:
            raise ValueError("CUDA graphs need the model on an NVIDIA GPU (--device cuda)")
        if max_len > model.max_len:
            raise ValueError(f"max_len {max_len} is over the model's limit of {model.max_len}")
        self.model, self.batch, self.max_len = model, batch, max_len
        self.device, self.dtype = p.device, p.dtype
        self.fingerprint = weights_fingerprint(model)
        self.cache = StaticKVCache(model.n_layer, batch, model.n_kv_heads, max_len, model.head_dim,
                                   p.dtype, p.device)
        self.graphs = {}
        for T in step_sizes:
            self.capture(T, warmup)

    @torch.no_grad()
    def capture(self, T: int, warmup: int = 2):
        """Record a T-token step. Only call this between generations: the warm-up runs write
        scratch values into the first T slots."""
        if T in self.graphs:
            return
        ids = torch.zeros(self.batch, T, dtype=torch.long, device=self.device)
        start = torch.zeros(self.batch, 1, dtype=torch.long, device=self.device)

        def step():
            return self.model(ids, ctx=StaticContext(self.cache, start, T))

        # Warm up on a side stream first: cuBLAS picks its kernels, Triton compiles, and the
        # allocator settles, none of which may happen during capture.
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(warmup):
                step()
        torch.cuda.current_stream(self.device).wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = step()
        self.graphs[T] = (graph, ids, start, logits)

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        """Run the prompt the normal way (its length varies, so no graph) and load the cache.
        ids: [batch, P]. Returns logits [batch, P, vocab]."""
        B, P = ids.shape
        if B != self.batch or P > self.max_len:
            raise ValueError(f"prompt of shape {tuple(ids.shape)} doesn't fit a {self.batch} x {self.max_len} cache")
        cache = KVCache(self.model.n_layer)
        logits = self.model(ids.to(self.device), cache)
        self.cache.load(cache)
        return logits

    @torch.no_grad()
    def run(self, ids: torch.Tensor, start: int) -> torch.Tensor:
        """Process ids [batch, T] at positions start .. start+T-1 (the same for every row).

        Replays the T-token graph if one was captured, else runs the same step eagerly.
        Returns logits [batch, T, vocab]. When replayed, that is a buffer the next replay
        overwrites: use it (or copy it) before the next call.
        """
        T = ids.shape[1]
        if start + T > self.max_len:
            raise ValueError(f"cache full: positions up to {start + T - 1}, room for {self.max_len}")
        if T not in self.graphs:
            start_t = torch.full((self.batch, 1), start, dtype=torch.long, device=self.device)
            return self.model(ids.to(self.device), ctx=StaticContext(self.cache, start_t, T))
        graph, ids_buf, start_buf, logits = self.graphs[T]
        ids_buf.copy_(ids)
        start_buf.fill_(start)
        graph.replay()
        return logits


def get_decoder(model, batch: int, max_len: int, step_sizes=(1,), role: str = "main") -> GraphedDecoder:
    """A GraphedDecoder for this model and shape, reused across calls (capturing takes a moment).
    Keeps the MAX_DECODERS most recently used per model. `role` keeps two users of the same model
    at the same time (say, one model drafting for itself) from sharing a cache."""
    decoders = model.__dict__.setdefault("_cuda_graph_decoders", DecoderCache())
    p = next(p for p in model.parameters() if p.is_floating_point())
    key = (batch, max_len, p.device, p.dtype, role)
    dec = decoders.get(key)
    if dec is not None and dec.fingerprint != weights_fingerprint(model):   # weights moved: start over
        decoders.clear()
        dec = None
    if dec is None:
        dec = GraphedDecoder(model, batch, max_len, step_sizes)
        decoders[key] = dec
        while len(decoders) > MAX_DECODERS:
            decoders.popitem(last=False)
    else:
        decoders.move_to_end(key)
        for T in step_sizes:
            dec.capture(T)
    return dec
