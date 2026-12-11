"""Week 7: weight-only quantization.

Store each weight in 8 or 4 bits instead of 32, plus a few scale factors, and turn it
back into floats just before the matrix multiply.

  int8: one scale per output row ("per-channel"). ~4x smaller than fp32, near-zero quality loss.
  int4: one scale per group of 128 weights ("group-wise"); two weights packed into each byte.
        ~8x smaller than fp32, small quality loss. Groups keep one outlier from ruining a whole row.

Honest note: this version saves MEMORY but not time. Dequantizing the whole matrix before
each multiply costs time; the speed win needs a fused dequant-matmul kernel on a GPU.
Measure quality with eval_perplexity.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 128):
        super().__init__()
        if bits not in (8, 4):
            raise ValueError("bits must be 8 or 4")
        self.bits, self.group_size = bits, group_size
        self.in_features, self.out_features = linear.in_features, linear.out_features
        W = linear.weight.detach().float()                           # [out, in]
        dtype = linear.weight.dtype
        if bits == 8:
            scale = (W.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-8)
            self.register_buffer("qweight", torch.round(W / scale).clamp(-127, 127).to(torch.int8))
        else:
            pad = (-self.in_features) % group_size
            Wg = F.pad(W, (0, pad)).view(self.out_features, -1, group_size)   # [out, groups, g]
            scale = (Wg.abs().amax(dim=-1, keepdim=True) / 7).clamp(min=1e-8)
            q = (torch.round(Wg / scale).clamp(-8, 7) + 8).to(torch.uint8)   # 0..15
            self.register_buffer("qweight", q[..., 0::2] | (q[..., 1::2] << 4))
        self.register_buffer("scale", scale.to(dtype))
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())

    def dequantize(self, dtype=torch.float32):
        if self.bits == 8:
            return self.qweight.to(dtype) * self.scale.to(dtype)
        q = torch.stack([self.qweight & 0xF, self.qweight >> 4], dim=-1).flatten(-2).to(dtype) - 8
        return (q * self.scale.to(dtype)).flatten(1)[:, :self.in_features]

    def forward(self, x):
        return F.linear(x, self.dequantize(x.dtype), self.bias)

    def extra_repr(self):
        return f"{self.in_features} -> {self.out_features}, int{self.bits}"


def quantize_model(model: nn.Module, bits: int = 8, group_size: int = 128, skip=("lm_head",)):
    """Replaces every nn.Linear (except names in `skip`) with a QuantLinear, in place."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(s in full for s in skip):
                setattr(module, child_name, QuantLinear(child, bits, group_size))
    return model


def model_size_mb(model: nn.Module) -> float:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return total / 2**20
