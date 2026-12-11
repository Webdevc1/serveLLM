import tiktoken
import torch
import torch.nn as nn

from servellm.quant import QuantLinear, model_size_mb, quantize_model


def max_scale(q):
    s = q.scale.float()
    if q.bits == 4:
        s = s.squeeze(-1).repeat_interleave(q.group_size, dim=1)[:, :q.in_features]
    return s


def test_int8_error_within_half_a_step():
    torch.manual_seed(0)
    lin = nn.Linear(256, 128)
    q = QuantLinear(lin, 8)
    assert ((q.dequantize() - lin.weight).abs() <= max_scale(q) / 2 + 1e-6).all()
    x = torch.randn(4, 256)
    assert ((q(x) - lin(x)).norm() / lin(x).norm()) < 0.01


def test_int4_packing_and_padding():
    torch.manual_seed(0)
    lin = nn.Linear(300, 64)                 # 300 isn't a multiple of 128: exercises padding
    q = QuantLinear(lin, 4, group_size=128)
    assert q.qweight.dtype == torch.uint8
    assert ((q.dequantize() - lin.weight).abs() <= max_scale(q) / 2 + 1e-6).all()


def test_gpt2_int8_close_and_smaller():
    from servellm.weights import load_gpt2
    fp = load_gpt2()[0]
    q8 = quantize_model(load_gpt2()[0], 8)
    ids = torch.tensor([tiktoken.get_encoding("gpt2").encode("The capital of India is")])
    with torch.no_grad():
        a, b = fp(ids)[0, -1], q8(ids)[0, -1]
    assert torch.nn.functional.cosine_similarity(a, b, dim=0) > 0.99
    assert model_size_mb(q8) < 0.6 * model_size_mb(fp)
