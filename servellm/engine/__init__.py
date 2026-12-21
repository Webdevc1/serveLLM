"""The serving engine (Weeks 5, 6, 9 and 14).

  sequence.py       one request: its tokens, sampling settings, and where its cache lives
  block_manager.py  hands out fixed-size blocks of KV memory; shares blocks between
                    requests with the same prefix (prefix caching)
  paged_cache.py    the physical KV memory, and attention that reads it block by block
                    (decoding sequences all together in one batched call)
  scheduler.py      continuous batching: decides, every step, which requests run and how
                    many tokens each gets (chunked prefill), and who gets paused when memory runs out
  engine.py         ties it together: one step() = schedule, run the model once, sample
  graphs.py         CUDA graphs for decode-only steps: padded batch sizes, a trash block for padding
"""
from .engine import Engine
from .sequence import SamplingParams, Sequence, StepEvent

__all__ = ["Engine", "SamplingParams", "Sequence", "StepEvent"]
