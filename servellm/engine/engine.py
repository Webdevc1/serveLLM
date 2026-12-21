"""The engine: one step() = schedule, run the model once over every scheduled token, sample."""
import dataclasses
import itertools
import time

import torch

from ..sampling import sample_next
from .block_manager import BlockManager
from .paged_cache import PagedContext, PagedKVCache
from .scheduler import Scheduler
from .sequence import SamplingParams, Sequence, StepEvent


class Engine:
    def __init__(self, model, kv_cache_mb: float = 256, block_size: int = 16, max_batch_tokens: int = 512,
                 max_seqs: int = 64, prefix_caching: bool = True, num_blocks: int | None = None):
        self.model = model
        p = next(p for p in model.parameters() if p.is_floating_point())
        self.device, self.dtype = p.device, p.dtype
        per_block = PagedKVCache.bytes_per_block(model.n_layer, block_size, model.n_kv_heads, model.head_dim, self.dtype)
        if num_blocks is None:
            num_blocks = max(1, int(kv_cache_mb * 2**20) // per_block)
        self.block_size, self.bytes_per_block = block_size, per_block
        self.kv = PagedKVCache(model.n_layer, num_blocks, block_size, model.n_kv_heads, model.head_dim,
                               self.dtype, self.device)
        self.bm = BlockManager(num_blocks, block_size, prefix_caching)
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

        bs = self.block_size
        ids, pos, slots, meta, sample_rows, sample_seqs = [], [], [], [], [], []
        for seq, n in batch:
            start = seq.num_computed
            q_start = len(ids)
            ids += seq.tokens[start:start + n]
            for p in range(start, start + n):
                pos.append(p)
                slots.append(seq.block_table[p // bs] * bs + p % bs)
            ctx_len = start + n
            table = torch.tensor(seq.block_table[:self.bm.blocks_needed(ctx_len)], device=self.device)
            meta.append((q_start, n, ctx_len, table))
            if n == seq.pending:                       # this chunk reaches the end: sample a token
                sample_rows.append(q_start + n - 1)
                sample_seqs.append(seq)

        dev = self.device
        ctx = PagedContext(self.kv, torch.tensor([pos], device=dev), torch.tensor(slots, device=dev), meta)
        h = self.model.hidden(torch.tensor([ids], device=dev), ctx)          # [1, N, C]
        logits = self.model.logits(h[0, sample_rows]).float() if sample_rows else None

        for seq, n in batch:
            seq.num_computed += n
            self.bm.register_full_blocks(seq)
        self.steps += 1
        self.peak_blocks = max(self.peak_blocks, self.bm.num_used)
        self.peak_running = max(self.peak_running, len(self.scheduler.running))

        now = time.perf_counter()
        for i, seq in enumerate(sample_seqs):
            p = seq.params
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
                "kv_cache_mb": round(self.bm.num_blocks * self.bytes_per_block / 2**20, 1)}
