"""Proves your Llama-style model matches Hugging Face on SmolLM2 (downloaded in Week 3)."""
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from servellm.cache import KVCache
from servellm.llama import load_llama
from servellm.tokenizer import Tokenizer

PATH = "weights/smollm2"
pytestmark = pytest.mark.skipif(not Path(PATH, "model.safetensors").exists(),
                                reason="run: python download_model.py smollm2")


@pytest.fixture(scope="module")
def setup():
    tok = Tokenizer(PATH)
    ours = load_llama(PATH)
    ref = transformers.AutoModelForCausalLM.from_pretrained(PATH, torch_dtype=torch.float32).eval()
    ids = torch.tensor([tok.encode(tok.format_chat([{"role": "user", "content": "What is the capital of India?"}]))])
    return ours, ref, ids


@torch.no_grad()
def test_logits_match_hugging_face(setup):
    ours, ref, ids = setup
    mine, theirs = ours(ids), ref(ids).logits
    max_diff = (mine - theirs).abs().max().item()
    assert max_diff < 1e-2, f"largest difference in logits: {max_diff}"
    assert torch.equal(mine[0, -1].argmax(), theirs[0, -1].argmax())


@torch.no_grad()
def test_kv_cache_matches_full_forward(setup):
    ours, _, ids = setup
    full = ours(ids)
    cache = KVCache(ours.n_layer)
    ours(ids[:, :-3], cache)
    for t in range(ids.shape[1] - 3, ids.shape[1]):
        step = ours(ids[:, t:t + 1], cache)
        assert (step[0, -1] - full[0, t]).abs().max().item() < 1e-3
