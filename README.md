# ServeLLM

An LLM inference engine built from scratch in PyTorch: the model maths, the KV cache, a
continuous-batching scheduler, a paged KV cache with prefix caching, quantization, Triton
kernels, speculative decoding, and an OpenAI-compatible streaming API. Every optimization is
tested to leave the output unchanged and benchmarked to show what it buys.

## Features

| Area | What's implemented | Week |
| --- | --- | --- |
| Models | GPT-2 and Llama-style models (RoPE, RMSNorm, SwiGLU, grouped-query attention), outputs match Hugging Face | 1, 3 |
| Decoding | KV cache; greedy, temperature, top-k, top-p, seeded sampling | 2 |
| Batching | Static batching with padding masks; continuous batching with chunked prefill | 4, 5, 9 |
| Memory | Paged KV cache (block tables), preemption with recompute, prefix caching | 6, 9 |
| Speed | int8 / int4 weight-only quantization; Triton kernels (RMSNorm, SwiGLU, FlashAttention-style attention) | 7, 8 |
| Latency | Speculative decoding (exact for greedy and sampling) | 10 |
| Serving | OpenAI-compatible `/v1/chat/completions`, streaming over SSE, `/metrics` | 4, 11 |

How the pieces fit together, and why each design was chosen: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart (Windows, Anaconda Prompt)

    conda create -n servellm python=3.11 -y
    conda activate servellm
    pip install -r requirements.txt
    python download_model.py gpt2
    python download_model.py smollm2
    python download_model.py smollm2-135m

    python generate.py "What is the capital of India?" --model weights/smollm2 --chat
    python serve.py --model weights/smollm2

Then call it like OpenAI's API:

    curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" ^
         -d "{\"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of India?\"}], \"stream\": true}"

## Results

Every number comes from a script in this repo; run it again to reproduce. Results land in `benchmarks/`.

| Question | Script | Result file |
| --- | --- | --- |
| How much does the KV cache speed up decoding? | `benchmark.py` | `benchmarks/kv_cache.md` |
| How does throughput grow with batch size? | `benchmark_batch.py` | `benchmarks/batching_*.md` |
| Continuous vs static batching, paged memory, prefix caching | `bench_engine.py` | `benchmarks/engine_*.md` |
| Size and quality of int8 / int4 weights | `eval_perplexity.py` | `benchmarks/quantization_*.md` |
| Triton kernels vs PyTorch (GPU) | `bench_kernels.py` | `benchmarks/kernels.md` |
| Speculative decoding speedup | `benchmark_speculative.py` | `benchmarks/speculative.md` |
| ServeLLM vs Hugging Face transformers | `compare_hf.py` | `benchmarks/vs_hf_*.md` |
| Latency and throughput with many users | `load_test.py --spawn weights/gpt2` | `benchmarks/load_test_*.md` |

vLLM and llama.cpp comparisons: [docs/COMPARISON.md](docs/COMPARISON.md).

## Tests

    python -m pytest -v

- `test_parity.py`, `test_llama.py`: both models match Hugging Face's logits.
- `test_generation.py`: KV cache and batching never change the output.
- `test_engine.py`: the engine gives the same text however it batches, chunks, pages or preempts.
- `test_quant.py`: quantization error stays within half a quantization step.
- `test_speculative.py`: speculative decoding never changes the output.
- `test_kernels.py`: Triton kernels match PyTorch (GPU only).
- `test_server.py`: the API speaks OpenAI's format; streamed and normal replies match.

## Using a GPU

1. Install a CUDA build of PyTorch using the command from pytorch.org's install selector.
2. Add `--device cuda --dtype float16` to any script, or to `serve.py`.
3. Triton kernels turn on automatically when Triton is installed. It's Linux-first; on Windows
   try the community `triton-windows` package, or use a Kaggle notebook.

## Layout

    servellm/        model code (model.py, llama.py), cache.py, generation.py, sampling.py,
                     quant.py, kernels.py, speculative.py, server.py
    servellm/engine/ sequence.py, block_manager.py, paged_cache.py, scheduler.py, engine.py
    tests/           one file per feature
    benchmarks/      results written by the benchmark scripts
    docs/            architecture and comparison notes

## Status
- [ ] Week 1: GPT-2 from scratch, outputs match Hugging Face
- [ ] Week 2: sampling, KV cache, benchmark
- [ ] Week 3: Llama-style model running SmolLM2
- [ ] Week 4: batched generation; streaming OpenAI-compatible server
- [ ] Week 5: continuous batching
- [ ] Week 6: paged KV cache
- [ ] Week 7: int8 / int4 quantization
- [ ] Week 8: Triton kernels
- [ ] Week 9: prefix caching, chunked prefill, load test
- [ ] Week 10: speculative decoding; head-to-head comparisons
- [ ] Week 11: engine-backed server
