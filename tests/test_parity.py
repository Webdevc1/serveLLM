"""Proves your model computes exactly what Hugging Face's GPT-2 computes."""
import pytest
import tiktoken
import torch

transformers = pytest.importorskip("transformers")

from servellm.weights import load_gpt2

PROMPTS = ["Hello, my name is", "The capital of India is", "def fibonacci(n):"]


@pytest.fixture(scope="module")
def models():
    ours, _ = load_gpt2()
    reference = transformers.GPT2LMHeadModel.from_pretrained("weights/gpt2").eval()
    return ours, reference


@pytest.mark.parametrize("prompt", PROMPTS)
@torch.no_grad()
def test_logits_match(models, prompt):
    ours, reference = models
    ids = torch.tensor([tiktoken.get_encoding("gpt2").encode(prompt)])
    mine = ours(ids)
    theirs = reference(ids).logits
    assert mine.shape == theirs.shape
    max_diff = (mine - theirs).abs().max().item()
    assert max_diff < 1e-3, f"largest difference in logits: {max_diff}"
    assert torch.equal(mine[0, -1].argmax(), theirs[0, -1].argmax()), "different next-token prediction"
