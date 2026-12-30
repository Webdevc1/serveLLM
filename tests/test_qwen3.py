"""Qwen3 support, checked against Hugging Face on small random models (no download needed)."""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from servellm.cache import KVCache
from servellm.engine import Engine, SamplingParams
from servellm.loader import load_model

SMALL = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6)


@pytest.fixture(scope="module", params=[True, False], ids=["tied", "own output layer"])
def both(request, tmp_path_factory):
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(**SMALL, rope_theta=1_000_000.0, tie_word_embeddings=request.param)
    ref = transformers.Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():                                      # random norms, so a missing QK norm can't hide
        for name, p in ref.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    path = tmp_path_factory.mktemp("qwen3")
    ref.save_pretrained(path)
    return load_model(path), ref, path


@torch.no_grad()
def test_logits_match_hugging_face(both):
    ours, ref, _ = both
    ids = torch.randint(0, 300, (2, 200), generator=torch.Generator().manual_seed(1))
    assert (ours(ids) - ref(ids).logits).abs().max().item() < 1e-4


@torch.no_grad()
def test_kv_cache_matches_full_forward(both):
    ours, _, _ = both
    ids = torch.randint(0, 300, (1, 40), generator=torch.Generator().manual_seed(2))
    full, cache = ours(ids), KVCache(ours.n_layer)
    ours(ids[:, :-5], cache)
    for t in range(35, 40):
        assert (ours(ids[:, t:t + 1], cache)[0, -1] - full[0, t]).abs().max().item() < 1e-4


def test_engine_gives_the_same_tokens_as_hugging_face(both):
    ours, ref, _ = both
    prompts = [torch.randint(0, 300, (n,), generator=torch.Generator().manual_seed(n)).tolist() for n in (5, 40, 90)]
    got = Engine(ours, kv_cache_mb=8, max_batch_tokens=32).generate(prompts, SamplingParams(max_tokens=20))
    for prompt, out in zip(prompts, got):
        want = ref.generate(torch.tensor([prompt]), max_new_tokens=20, do_sample=False, eos_token_id=None, pad_token_id=0)[0, len(prompt):].tolist()
        assert out == want


def test_half_precision_and_quantized_loading(both):
    _, _, path = both
    half = load_model(path, dtype="bfloat16")
    assert {p.dtype for p in half.parameters()} == {torch.bfloat16}
    assert load_model(path, quantize=8)(torch.tensor([[1, 2, 3]])).shape == (1, 3, 300)


def test_nothing_is_left_unloaded(both, tmp_path):
    """The model is built without memory, so a forgotten weight would still be on the 'meta' device."""
    from safetensors.torch import load_file, save_file
    ours, _, path = both
    assert not any(t.is_meta for t in ours.state_dict().values())
    weights = load_file(path / "model.safetensors")
    weights.pop("model.layers.1.self_attn.q_norm.weight")
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text((path / "config.json").read_text())
    with pytest.raises(KeyError, match="q_norm"):
        load_model(tmp_path)
