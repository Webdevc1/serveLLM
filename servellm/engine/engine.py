"""The engine: one step() = schedule, run the model once over every scheduled token, sample.

Week 14 made a step cheap on a GPU, where each kernel launch and each CPU-GPU copy costs
more than the maths of a small model:
  - sequences decoding one token are attended together in one batched call (paged_cache.py);
  - a step's inputs travel to the GPU in one or two copies, not one per sequence;
  - greedy tokens for every sequence come back in one transfer, not one .item() per sequence;
  - with cuda_graphs=True, decode-only steps replay a recorded CUDA graph (graphs.py).
"""
import dataclasses
import itertools
import time

import torch

from .. import kernels
from ..sampling import sample_next
from .block_manager import BlockManager, cdiv
from .graphs import DecodeGraphs
from .paged_cache import PagedContext, PagedKVCache
from .scheduler import Scheduler
from .sequence import SamplingParams, Sequence, StepEvent


class Engine:
    def __init__(self, model, kv_cache_mb: float = 256, block_size: int = 16, max_batch_tokens: int = 512,
                 max_seqs: int = 64, prefix_caching: bool = True, num_blocks: int | None = None,
                 cuda_graphs: bool = False, graph_max_tokens: int | None = None):
        self.model = model
        p = next(p for p in model.parameters() if p.is_floating_point())
        self.device, self.dtype = p.device, p.dtype
        per_block = PagedKVCache.bytes_per_block(model.n_layer, block_size, model.n_kv_heads, model.head_dim, self.dtype)
        if num_blocks is None:
            num_blocks = max(1, int(kv_cache_mb * 2**20) // per_block)
        self.block_size, self.bytes_per_block = block_size, per_block
        # With CUDA graphs, one extra physical block (index num_blocks) soaks up the writes of
        # padding rows. The block manager never hands it out.
        self.kv = PagedKVCache(model.n_layer, num_blocks + (1 if cuda_graphs else 0), block_size,
                               model.n_kv_heads, model.head_dim, self.dtype, self.device)
        self.bm = BlockManager(num_blocks, block_size, prefix_caching)
        self.graphs = None
        if cuda_graphs:
            if graph_max_tokens is None:   # the PagedAttention kernel makes long tables cheap to attend
                probe = torch.empty(1, 1, model.head_dim, dtype=self.dtype, device=self.device)
                graph_max_tokens = 2048 if kernels.paged_ok(probe, block_size) else 1024
            max_blocks = cdiv(min(graph_max_tokens, model.max_len), block_size)
            self.graphs = DecodeGraphs(model, self.kv, trash=num_blocks, max_blocks=max_blocks)
        self.scheduler = Scheduler(self.bm, max_batch_tokens, max_seqs)
        self._ids = itertools.count()
        self.steps, self.peak_blocks, self.peak_running = 0, 0, 0

    # ---- requests ----
    def add_request(self, prompt, params: SamplingParams | None = None) -> Sequence:
        params = params or SamplingParams()
        if not prompt:
            raise ValueError("Empty prompt")
        if len(prompt) >= self.model.max_len:
            raise ValueError(f"Prompt is {len(prompt)} tokens; the model's limit is {self.model.max_len - 1}")
        if self.bm.blocks_needed(len(prompt) + 1) > self.bm.num_blocks:
            raise ValueError("Prompt doesn't fit in the KV cache; increase kv_cache_mb")
        if params.constraint is not None:          # each sequence tracks its own position in the JSON
            params = dataclasses.replace(params, constraint=params.constraint.fresh())
        seq = Sequence(next(self._ids), prompt, params)
        self.scheduler.add(seq)
        return seq

    def abort(self, seq: Sequence):
        if seq.status != "finished":
            self.scheduler.finish(seq, "abort")

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    # ---- one step ----
    @torch.no_grad()
    def step(self):
        batch = self.scheduler.schedule()
        events = [StepEvent(s.id, None, True, s.finish_reason) for s in self.scheduler.just_finished]
        self.scheduler.just_finished.clear()
        if not batch:
            return events

        bs, dev = self.block_size, self.device
        ids, pos, slots, chunks, sample_rows, sample_seqs = [], [], [], [], [], []
        dec_rows, dec_tables, dec_lens = [], [], []
        for seq, n in batch:
            start = seq.num_computed
            q_start = len(ids)
            ids += seq.tokens[start:start + n]
            for p in range(start, start + n):
                pos.append(p)
                slots.append(seq.block_table[p // bs] * bs + p % bs)
            ctx_len = start + n
            table = seq.block_table[:self.bm.blocks_needed(ctx_len)]
            if n == 1:                                 # one new token: joins the batched decode call
                dec_rows.append(q_start)
                dec_tables.append(table)
                dec_lens.append(ctx_len)
            else:                                      # a prompt chunk: attended on its own
                chunks.append((q_start, n, ctx_len, table))
            if n == seq.pending:                       # this chunk reaches the end: sample a token
                sample_rows.append(q_start + n - 1)
                sample_seqs.append(seq)

        widest = max((len(t) for t in dec_tables), default=0)
        if not chunks and self.graphs is not None and self.graphs.fits(len(ids), widest):
            all_logits = self.graphs.run(ids, pos, slots, dec_tables, dec_lens)      # decode-only: replay
            logits = all_logits[sample_rows] if len(sample_rows) < len(ids) else all_logits
        else:
            step = torch.tensor([ids, pos, slots], device=dev)                  # one copy for the step
            decode = None
            if dec_rows:
                width = widest
                packed = torch.tensor([[r, n] + t + [0] * (width - len(t))       # padding is masked out
                                       for r, n, t in zip(dec_rows, dec_lens, dec_tables)], device=dev)
                decode = (packed[:, 0], packed[:, 2:], packed[:, 1])
            seq_meta = [(q0, n, c, torch.tensor(t, device=dev)) for q0, n, c, t in chunks]
            ctx = PagedContext(self.kv, step[1:2], step[2], seq_meta, decode,
                               decode_only=not chunks and dec_rows == list(range(len(ids))))
            h = self.model.hidden(step[0:1], ctx)                               # [1, N, C]
            logits = self.model.logits(h[0, sample_rows]).float() if sample_rows else None

        for seq, n in batch:
            seq.num_computed += n
            self.bm.register_full_blocks(seq)
        self.steps += 1
        self.peak_blocks = max(self.peak_blocks, self.bm.num_used)
        self.peak_running = max(self.peak_running, len(self.scheduler.running))

        # Greedy rows: one argmax for all of them and one transfer back. Others: one at a time.
        tokens = [None] * len(sample_seqs)
        greedy = [i for i, s in enumerate(sample_seqs) if s.params.temperature == 0 and s.params.constraint is None]
        if greedy:
            picked = logits if len(greedy) == len(sample_seqs) else logits[greedy]
            for i, t in zip(greedy, picked.argmax(dim=-1).tolist()):
                tokens[i] = t

        now = time.perf_counter()
        for i, seq in enumerate(sample_seqs):
            p = seq.params
            token = tokens[i]
            if token is None:
                row = logits[i:i + 1]
                if p.constraint is not None:
                    row = p.constraint.apply(row)
                token = sample_next(row, p.temperature, p.top_k, p.top_p, seq.generator).item()
            if seq.first_token_at is None:
                seq.first_token_at = now
            if token in p.stop_token_ids or (p.constraint is not None and token == p.constraint.index.eos_id):
                self.scheduler.finish(seq, "stop")
                events.append(StepEvent(seq.id, None, True, "stop"))
                continue
            seq.output.append(token)
            json_done = False
            if p.constraint is not None:
                p.constraint.advance(token)
                json_done = p.constraint.done
            reason = "stop" if json_done else None
            if reason is None and (len(seq.output) >= p.max_tokens or seq.num_tokens >= self.model.max_len):
                reason = "length"
            if reason:
                self.scheduler.finish(seq, reason)
            events.append(StepEvent(seq.id, token, reason is not None, reason))
        return events

    def capture_graphs(self):
        """Record every decode graph this engine can need now, instead of on first use."""
        if self.graphs is not None:
            self.graphs.capture_all(self.scheduler.max_seqs)

    # ---- convenience ----
    def generate(self, prompts, params=None):
        """Offline batch: runs every prompt to completion. Returns the new tokens of each."""
        plist = params if isinstance(params, list) else [params or SamplingParams()] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, plist)]
        while self.has_work():
            self.step()
        return [s.output for s in seqs]

    def stats(self) -> dict:
        return {"steps": self.steps, "preemptions": self.scheduler.num_preemptions,
                "num_blocks": self.bm.num_blocks, "blocks_used": self.bm.num_used,
                "peak_blocks": self.peak_blocks, "peak_running": self.peak_running,
                "running": len(self.scheduler.running), "waiting": len(self.scheduler.waiting),
                "prefix_cache_hit_rate": round(self.bm.hit_rate(), 3),
                "graph_replays": self.graphs.replays if self.graphs is not None else 0,
                "kv_cache_mb": round(self.bm.num_blocks * self.bytes_per_block / 2**20, 1)}
