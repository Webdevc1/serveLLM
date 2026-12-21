"""Week 13: CUDA graphs must never change the output, only the speed.

The static cache and context are plain PyTorch, so they are checked on the CPU too. Capturing
and replaying real graphs needs an NVIDIA GPU; those tests are skipped without one.
"""
import copy
from pathlib import Path

import pytest
import tiktoken
import torch

from servellm.cache import KVCache
from servellm.cuda_graph import DecoderCache, StaticContext, StaticKVCache, bucket_len, get_decoder
from servellm.generation import generate, stream
from servellm.quant import quantize_model
from servellm.speculative import speculative_generate
from servellm.weights import load_gpt2

SMOL = "weights/smollm2-135m"
has_smol = Path(SMOL, "model.safetensors").exists()
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def encode(text):
    return torch.tensor([tiktoken.get_encoding("gpt2").encode(text)])


@pytest.fixture(scope="module")
def gpt2():
    return load_gpt2()[0]


def static_for(model, length, device="cpu"):
    return StaticKVCache(model.n_layer, 1, model.n_kv_heads, length, model.head_dim, torch.float32, device)


def at(n, device="cpu"):
    return torch.tensor([[n]], device=device)


def test_bucket_len():
    assert bucket_len(1, 1024) == 256
    assert bucket_len(256, 1024) == 256
    assert bucket_len(257, 1024) == 512
    assert bucket_len(5000, 1024) == 1024


@torch.no_grad()
def check_static_decode_matches(model, ids, steps=12, length=64):
    """Decode greedily with the normal growing cache and with StaticContext (eager, no graph):
    every step's logits must agree."""
    cache = KVCache(model.n_layer)
    ref = model(ids, cache)
    static = static_for(model, length)
    static.load(cache)
    got, n = ref, ids.shape[1]
    for _ in range(steps):
        tok = ref[:, -1:].argmax(-1)
        assert torch.equal(tok, got[:, -1:].argmax(-1))
        ref = model(tok, cache)
        got = model(tok, ctx=StaticContext(static, at(n), 1))
        n += 1
        assert (ref - got).abs().max().item() < 1e-4


def test_static_context_matches_growing_cache(gpt2):
    check_static_decode_matches(gpt2, encode("The quick brown fox jumps over the lazy dog because"))


@pytest.mark.skipif(not has_smol, reason="run: python download_model.py smollm2-135m")
def test_static_context_with_grouped_query_attention():
    from servellm.llama import load_llama
    from servellm.tokenizer import Tokenizer
    model = load_llama(SMOL)                       # 9 query heads share 3 K/V heads
    ids = torch.tensor([Tokenizer(SMOL).encode("The capital of India is")])
    check_static_decode_matches(model, ids, steps=8)


@torch.no_grad()
def test_multi_token_step_and_rollback(gpt2):
    """A speculative verify step writes several tokens at once, then may roll back: with a
    static cache that is just moving the position back."""
    ids = encode("Speculative decoding checks several guesses")
    guesses, other = encode(" at once and"), encode(" in one go")
    P = ids.shape[1]

    cache = KVCache(gpt2.n_layer)
    gpt2(ids, cache)
    static = static_for(gpt2, 64)
    static.load(cache)

    ref = gpt2(guesses, cache)                                   # several tokens in one step
    got = gpt2(guesses, ctx=StaticContext(static, at(P), guesses.shape[1]))
    assert (ref - got).abs().max().item() < 1e-4

    cache.truncate(P + 1)                                        # keep only the first guess
    ref = gpt2(other, cache)
    got = gpt2(other, ctx=StaticContext(static, at(P + 1), other.shape[1]))   # overwrite the rest
    assert (ref - got).abs().max().item() < 1e-4


def test_copied_model_starts_without_graphs(gpt2):
    class Uncopyable:                              # stands in for a captured CUDA graph
        def __deepcopy__(self, memo):
            raise TypeError("CUDA graphs can't be copied")
    model = copy.deepcopy(gpt2)
    model.__dict__.setdefault("_cuda_graph_decoders", DecoderCache())["key"] = Uncopyable()
    assert len(copy.deepcopy(model)._cuda_graph_decoders) == 0


def test_cuda_graph_on_cpu_gives_a_clear_error(gpt2):
    with pytest.raises(ValueError, match="NVIDIA GPU"):
        list(stream(gpt2, encode("Hello"), 3, cuda_graph=True))


# ---------------------------------------------------------------- real graphs (GPU only)

@pytest.fixture(scope="module")
def gpt2_gpu(gpt2):
    return copy.deepcopy(gpt2).cuda()


@needs_gpu
def test_graphed_generation_gives_identical_tokens(gpt2_gpu):
    ids = encode("The capital of India is").cuda()
    want = generate(gpt2_gpu, ids, 40)
    got = generate(gpt2_gpu, ids, 40, cuda_graph=True)
    assert torch.equal(want, got)
    again = generate(gpt2_gpu, ids, 40, cuda_graph=True)         # reuses the captured graph
    assert torch.equal(want, again)


@needs_gpu
def test_graph_is_captured_and_reused(gpt2_gpu):
    ids = encode("Hello there").cuda()
    list(stream(gpt2_gpu, ids, 5, cuda_graph=True))
    dec = get_decoder(gpt2_gpu, 1, bucket_len(ids.shape[1] + 5, gpt2_gpu.max_len))
    assert 1 in dec.graphs
    assert get_decoder(gpt2_gpu, 1, dec.max_len) is dec


@needs_gpu
def test_graphed_batch_gives_identical_tokens(gpt2_gpu):
    ids = torch.cat([encode("One two three four five")[:, :4],
                     encode("Monday Tuesday Wednesday Thursday Friday")[:, :4]]).cuda()   # same length, no padding
    assert torch.equal(generate(gpt2_gpu, ids, 16), generate(gpt2_gpu, ids, 16, cuda_graph=True))


@needs_gpu
@pytest.mark.skipif(not has_smol, reason="run: python download_model.py smollm2-135m")
def test_graphed_llama_gives_identical_tokens():
    from servellm.llama import load_llama
    from servellm.tokenizer import Tokenizer
    tok = Tokenizer(SMOL)
    model = load_llama(SMOL).cuda()
    ids = torch.tensor([tok.encode(tok.format_chat([{"role": "user", "content": "Name three rivers in India."}]))]).cuda()
    assert torch.equal(generate(model, ids, 32), generate(model, ids, 32, cuda_graph=True))


@needs_gpu
def test_graphed_speculative_equals_target_alone(gpt2_gpu):
    draft = quantize_model(copy.deepcopy(gpt2_gpu), 8)
    ids = encode("The best way to learn programming is").cuda()
    want = generate(gpt2_gpu, ids, 24)[0, ids.shape[1]:].tolist()
    for k in (1, 3, 5):
        out, stats = speculative_generate(gpt2_gpu, draft, ids, 24, k=k, cuda_graph=True)
        assert out == want, f"k={k}"
        assert stats["target_calls"] < 24


@needs_gpu
def test_model_drafting_for_itself_does_not_share_a_cache(gpt2_gpu):
    ids = encode("Every guess is accepted when").cuda()
    want = generate(gpt2_gpu, ids, 16)[0, ids.shape[1]:].tolist()
    out, stats = speculative_generate(gpt2_gpu, gpt2_gpu, ids, 16, k=4, cuda_graph=True)
    assert out == want and stats["acceptance_rate"] > 0.9
