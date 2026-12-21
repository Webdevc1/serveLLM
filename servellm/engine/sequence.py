import time
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = None
    stop_token_ids: tuple = ()
    constraint: Any = None      # structured.JsonConstraint: restrict output to JSON matching a schema


@dataclass
class StepEvent:
    """What happened to one request during one engine step."""
    seq_id: int
    token: int | None          # the new token, or None (finished without one / still prefilling)
    finished: bool
    finish_reason: str | None = None   # "stop" | "length" | "abort" | "error"


class Sequence:
    """One request moving through the engine."""

    def __init__(self, seq_id: int, prompt, params: SamplingParams):
        self.id = seq_id
        self.prompt = list(prompt)
        self.params = params
        self.output = []
        self.num_computed = 0       # tokens whose keys/values are already in the paged cache
        self.block_table = None     # the physical cache blocks holding this sequence, in order
        self.block_hashes = []      # hashes of its full blocks (prefix caching)
        self.status = "waiting"     # waiting -> running -> finished (back to waiting if preempted)
        self.finish_reason = None
        self.generator = torch.Generator().manual_seed(params.seed) if params.seed is not None else None
        self.arrived = time.perf_counter()
        self.first_token_at = None
        self.finished_at = None

    @property
    def tokens(self):
        return self.prompt + self.output

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.output)

    @property
    def pending(self) -> int:
        """Tokens that still have to go through the model before we can sample the next one."""
        return self.num_tokens - self.num_computed
