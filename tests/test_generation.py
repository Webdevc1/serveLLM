"""Proves the KV cache changes nothing about the output, only the speed."""
import pytest
import tiktoken
import torch

from servellm.generation import generate
from servellm.model import KVCache
from servellm.weights import load_gpt2


@pytest.fixture(scope="module")
def model():
    return load_gpt2()[0]


def encode(text):
    return torch.tensor([tiktoken.get_encoding("gpt2").encode(text)])


@torch.no_grad()
def test_cached_logits_match_full_forward(model):
    ids = encode("The quick brown fox jumps over the lazy dog because")
    full = model(ids)                                  # everything at once, no cache
    cache = KVCache(model.cfg.n_layer)
    model(ids[:, :5], cache)                           # prefill the first 5 tokens
    for t in range(5, ids.shape[1]):                   # then feed the rest one by one
        step = model(ids[:, t:t + 1], cache)
        # The step and the full pass multiply matrices of different shapes, so float32 rounds their sums
        # differently. GPT-2's logits are around 100 in size: allow 1e-5 of each value on top of 1e-4.
        torch.testing.assert_close(step[0, -1], full[0, t], rtol=1e-5, atol=1e-4)


def test_greedy_text_same_with_and_without_cache(model):
    ids = encode("The capital of India is")
    with_cache = generate(model, ids, 20, use_cache=True)
    without = generate(model, ids, 20, use_cache=False)
    assert torch.equal(with_cache, without)


def test_batch_gives_same_text_as_one_at_a_time(model):
    from servellm.generation import generate_batch
    prompts = ["The capital of India is", "Hello", "In 1969, the first person to walk on the moon was"]
    enc = tiktoken.get_encoding("gpt2")
    batched = generate_batch(model, [enc.encode(p) for p in prompts], 15)
    for prompt, got in zip(prompts, batched):
        ids = encode(prompt)
        alone = generate(model, ids, 15)[0, ids.shape[1]:].tolist()
        assert got == alone, f"batching changed the output for {prompt!r}"
