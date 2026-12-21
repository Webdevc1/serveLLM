# Quantization: gpt2

Perplexity on 8,000 tokens of WikiText-2 (test), window 512.

| Weights | Model size (MB) | Perplexity | Change vs fp32 | Eval speed (tokens/s) |
| --- | --- | --- | --- | --- |
| fp32 | 475 | 42.18 | +0.0% | 971 |
| int8 | 232 | 42.17 | -0.0% | 811 |
| int4 | 194 | 49.51 | +17.4% | 778 |

Weight-only quantization saves memory; the dequantize step costs time on CPU.
