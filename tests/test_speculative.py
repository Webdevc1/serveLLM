"""Speculative decoding must never change the output, whatever the draft model is."""
import copy

import pytest
import tiktoken
import torch

from servellm.generation import generate
from servellm.quant import quantize_model
from servellm.speculative import speculative_generate
from servellm.weights import load_gpt2


@pytest.fixture(scope="module")
def models():
    target = load_gpt2()[0]
    draft = quantize_model(copy.deepcopy(target), 8)     # a slightly different model, same tokenizer
    return target, draft


@pytest.fixture(scope="module")
def ids():
    return torch.tensor([tiktoken.get_encoding("gpt2").encode("The best way to learn programming is")])


def test_greedy_output_equals_target_alone(models, ids):
    target, draft = models
    want = generate(target, ids, 24)[0, ids.shape[1]:].tolist()
    for k in (1, 3, 5):
        out, _ = speculative_generate(target, draft, ids, 24, k=k)
        assert out == want, f"k={k} changed the output"


def test_perfect_draft_is_always_accepted(models, ids):
    target, _ = models
    _, stats = speculative_generate(target, target, ids, 20, k=4)
    assert stats["acceptance_rate"] == 1.0


def test_sampling_is_repeatable(models, ids):
    target, draft = models
    run = lambda: speculative_generate(target, draft, ids, 16, k=3, temperature=0.8,
                                       generator=torch.Generator().manual_seed(1))[0]
    a, b = run(), run()
    assert a == b and len(a) == 16
