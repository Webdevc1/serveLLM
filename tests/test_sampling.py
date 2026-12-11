"""Sampling rules, checked on random scores (no model needed, runs instantly)."""
import torch

from servellm.sampling import sample_next


def scores():
    torch.manual_seed(0)
    return torch.randn(4, 100)


def test_temperature_zero_is_greedy():
    s = scores()
    assert torch.equal(sample_next(s, temperature=0), s.argmax(-1, keepdim=True))


def test_top_k_one_is_greedy():
    s = scores()
    assert torch.equal(sample_next(s, temperature=1.0, top_k=1), s.argmax(-1, keepdim=True))


def test_tiny_top_p_is_greedy():
    s = scores()
    assert torch.equal(sample_next(s, temperature=1.0, top_p=1e-6), s.argmax(-1, keepdim=True))


def test_top_k_never_picks_outside_the_k_best():
    s = scores()
    allowed = torch.topk(s, 5, dim=-1).indices
    g = torch.Generator().manual_seed(1)
    for _ in range(200):
        picked = sample_next(s, temperature=1.5, top_k=5, generator=g)
        assert (allowed == picked).any(dim=-1).all()


def test_same_seed_same_result():
    s = scores()
    a = sample_next(s, temperature=1.0, top_p=0.9, generator=torch.Generator().manual_seed(7))
    b = sample_next(s, temperature=1.0, top_p=0.9, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)
