"""The serving engine must give EXACTLY the same text as plain generation, however it
batches, chunks, pages or preempts. Block manager tests need no model and run instantly."""
import pytest
import tiktoken
import torch

from servellm.engine import Engine, SamplingParams
from servellm.engine.block_manager import BlockManager
from servellm.engine.sequence import Sequence
from servellm.generation import generate
from servellm.weights import load_gpt2


def seq(tokens, sid=0):
    return Sequence(sid, tokens, SamplingParams())


def test_blocks_are_given_back():
    bm = BlockManager(num_blocks=8, block_size=4)
    s = seq(list(range(10)))
    assert bm.allocate(s) == 0 and len(s.block_table) == 3 and bm.num_free == 5
    bm.release(s.block_table)
    assert bm.num_free == 8


def test_shared_prefix_reuses_blocks():
    bm = BlockManager(8, 4)
    a = seq(list(range(12)) + [100])
    bm.allocate(a)
    a.num_computed = 13
    bm.register_full_blocks(a)
    b = seq(list(range(12)) + [200], sid=1)
    assert bm.allocate(b) == 12
    assert b.block_table[:3] == a.block_table[:3]


def test_released_cached_block_is_revived():
    bm = BlockManager(8, 4)
    a = seq(list(range(9)))
    bm.allocate(a)
    a.num_computed = 9
    bm.register_full_blocks(a)
    bm.release(a.block_table)
    assert bm.num_free == 8
    assert bm.allocate(seq(list(range(9)), sid=1)) == 8


def test_out_of_memory_returns_none():
    bm = BlockManager(2, 4)
    assert bm.allocate(seq(list(range(9)))) is None and bm.num_free == 2


# ---------------- with the real model ----------------
PROMPTS = ["The capital of India is", "Hello, my name is",
           "In 1969, the first person to walk on the moon was", "def fibonacci(n):"]


def enc(text):
    return tiktoken.get_encoding("gpt2").encode(text)


@pytest.fixture(scope="module")
def model():
    return load_gpt2()[0]


@pytest.fixture(scope="module")
def reference(model):
    return [generate(model, torch.tensor([enc(p)]), 12)[0, len(enc(p)):].tolist() for p in PROMPTS]


def test_engine_matches_plain_generation(model, reference):
    assert Engine(model).generate([enc(p) for p in PROMPTS], SamplingParams(max_tokens=12)) == reference


def test_chunked_prefill_gives_same_output(model, reference):
    eng = Engine(model, max_batch_tokens=5)          # long prompts must be split across steps
    assert eng.generate([enc(p) for p in PROMPTS], SamplingParams(max_tokens=12)) == reference


def test_preemption_gives_same_output(model, reference):
    eng = Engine(model, num_blocks=8, block_size=4)  # too little memory for all four at once
    assert eng.generate([enc(p) for p in PROMPTS], SamplingParams(max_tokens=12)) == reference
    assert eng.stats()["preemptions"] > 0


def test_prefix_cache_hits_and_output_unchanged(model):
    system = enc("You are a helpful assistant. Answer every question clearly and briefly. " * 3)
    prompts = [system + enc(q) for q in (" What is 2+2?", " Name a planet.")]
    want = Engine(model, prefix_caching=False).generate(prompts, SamplingParams(max_tokens=8))
    eng = Engine(model)
    eng.generate(prompts[:1], SamplingParams(max_tokens=8))
    assert eng.generate(prompts[1:], SamplingParams(max_tokens=8)) == want[1:]
    assert eng.bm.hit_rate() > 0


def test_seeded_sampling_is_repeatable(model):
    p = SamplingParams(max_tokens=10, temperature=0.9, top_p=0.9, seed=3)
    assert Engine(model).generate([enc(PROMPTS[0])], p) == Engine(model).generate([enc(PROMPTS[0])], p)


def test_stop_token_ends_request(model, reference):
    first = reference[0][0]
    out = Engine(model).generate([enc(PROMPTS[0])], SamplingParams(max_tokens=10, stop_token_ids=(first,)))
    assert out == [[]]
