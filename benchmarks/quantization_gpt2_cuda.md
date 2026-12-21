# Quantization: gpt2

Perplexity on 20,000 tokens of WikiText-2 (test), window 512.

| Weights | Model size (MB) | Perplexity | Change vs fp32 | Eval speed (tokens/s) |
| --- | --- | --- | --- | --- |
| fp32 | 475 | 37.73 | +0.0% | 13321 |
| int8 | 232 | 37.70 | -0.1% | 14707 |
| int4 | 194 | 45.04 | +19.4% | 13447 |

Weight-only quantization saves memory; the dequantize step costs time on CPU.
