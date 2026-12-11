"""Continuous batching (Week 5) with chunked prefill (Week 9).

Static batching starts a batch together and waits for the LONGEST request to finish, so
short requests sit idle and new ones queue up. Continuous batching re-decides the batch at
EVERY step: finished requests leave immediately, new ones join immediately.

Each step has a token budget (max_batch_tokens):
  1. running requests go first: decoding ones need 1 token each; a long prompt still being
     prefilled gets a chunk of whatever budget is left (chunked prefill), so one huge prompt
     can't freeze everyone else's streaming;
  2. waiting requests are admitted while budget and memory allow.
When cache memory runs out, the NEWEST running request is preempted: its blocks are freed
and it goes back to the front of the queue, to be recomputed later (cheap with prefix caching).
"""
import time
from collections import deque


class Scheduler:
    def __init__(self, block_manager, max_batch_tokens: int = 512, max_seqs: int = 64):
        self.bm = block_manager
        self.max_batch_tokens, self.max_seqs = max_batch_tokens, max_seqs
        self.waiting = deque()
        self.running = []
        self.num_preemptions = 0
        self.just_finished = []      # stopped by the scheduler itself (e.g. cache too small)

    def add(self, seq):
        seq.status = "waiting"
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self):
        """Returns [(sequence, number of tokens to run this step), ...]."""
        budget, batch, scheduled = self.max_batch_tokens, [], set()

        for seq in list(self.running):
            if seq.status != "running":
                continue                                   # preempted earlier in this loop
            if budget == 0:
                break
            n = min(seq.pending, budget)
            preempted_self = False
            while not self.bm.ensure_capacity(seq, seq.num_computed + n):
                victim = next((s for s in reversed(self.running)
                               if s is not seq and s.id not in scheduled), None)
                if victim is None:
                    if len(self.running) == 1:             # alone and still no room: cache too small
                        self.finish(seq, "length")
                        self.just_finished.append(seq)
                    else:
                        self._preempt(seq)
                    preempted_self = True
                    break
                self._preempt(victim)
            if preempted_self:
                continue
            batch.append((seq, n))
            scheduled.add(seq.id)
            budget -= n

        while self.waiting and budget > 0 and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            cached = self.bm.allocate(seq)
            if cached is None:
                break                                      # not enough memory yet: try next step
            seq.num_computed = cached
            n = min(seq.pending, budget)
            self.waiting.popleft()
            seq.status = "running"
            self.running.append(seq)
            batch.append((seq, n))
            budget -= n
        return batch

    def _preempt(self, seq):
        self.bm.release(seq.block_table)
        seq.block_table, seq.block_hashes, seq.num_computed = None, [], 0
        seq.status = "waiting"
        self.running.remove(seq)
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def finish(self, seq, reason: str):
        if seq.status == "running":
            self.running.remove(seq)
        elif seq.status == "waiting" and seq in self.waiting:
            self.waiting.remove(seq)
        if seq.block_table is not None:
            self.bm.release(seq.block_table)
            seq.block_table = None
        seq.status, seq.finish_reason, seq.finished_at = "finished", reason, time.perf_counter()
