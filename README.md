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
| Structured output | Replies guaranteed to be valid JSON matching a JSON schema (`response_format`): schema compiled to an automaton, vocabulary trie, cached token masks | 12 |
| Launch overhead | CUDA graphs: each decode step recorded once and replayed with one launch (static KV cache; positions and masks computed on the GPU), for plain and speculative decoding | 13 |
| Engine on the GPU | Batched paged attention for decoding sequences; CUDA graphs for the engine's decode steps (padded batch sizes, a trash block for padding rows, one shared memory pool) | 14 |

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

Measured on a laptop with an AMD Ryzen CPU (8 cores) and an NVIDIA RTX 4060 Laptop GPU (8 GB), Windows,
PyTorch 2.15, float32 unless noted. `run_checks.bat` reruns every benchmark on the CPU and
`run_checks_gpu.bat` on the GPU; the numbers below are copied from the files they write in `benchmarks/`
(GPU files end in `_cuda`).

| What | CPU | GPU (RTX 4060 Laptop) |
| --- | --- | --- |
| **KV cache**: decode speed vs recomputing the whole sequence | 7.3x faster (256-token prompt) | 3.2x faster (512-token prompt) |
| **CUDA graphs**: one request at a time, vs the KV cache alone | - | GPT-2: 99 to **382 tokens/s (3.9x)**; SmolLM2-360M: 21.8 to **114.9 tokens/s (5.3x)**; identical tokens |
| **Batching**: total throughput vs one prompt | 5.2x at 16 prompts | 17.8x at 16, **62.0x at 64** (5,095 tokens/s) |
| **Engine**: static batching vs one request at a time | 1.6x | 4.7x |
| **Engine**: continuous batching vs one request at a time | **2.5x** | 5.0x; **11.8x with CUDA graphs** (1,206 tokens/s). SmolLM2-360M: 4.4x, **13.7x** with graphs |
| **Paged KV cache**: peak memory vs reserving the max length per request | 58.5 MB vs 576 MB | 82.1 MB vs 576 MB |
| **Prefix caching**: requests sharing a system prompt | 78% of prompt tokens reused, 1.25 s to 0.83 s | 88% reused, 0.32 s to 0.22 s |
| **int8 weights** (GPT-2) | 475 MB to 232 MB, perplexity unchanged | same, perplexity -0.1% |
| **int4 weights** (GPT-2) | 194 MB, perplexity +17.4% | 194 MB, perplexity +19.4% |
| **Speculative decoding** (SmolLM2-360M drafted by SmolLM2-135M) | 0.78-0.87x, slower | 0.60-0.71x; with CUDA graphs 92-103 tokens/s, still below the graphed target alone (114) ([why](#where-the-time-goes-on-the-gpu)) |
| **vs Hugging Face transformers** (SmolLM2-360M, batch 1) | 8.4 vs 8.7 tokens/s, identical tokens | 21.8 vs 24.4 tokens/s; **114.9 with CUDA graphs, 4.7x faster than Hugging Face**; identical tokens |
| **Load test** (streaming API, GPT-2) | 27.9 to 77.4 tokens/s from 1 to 8 users | 1 to 16 users: 67.7 to 849.9 tokens/s; with CUDA graphs 269.9 to **2,148.8 tokens/s**, 5 ms between tokens |
| **Triton kernels** (fp16) | - | RMSNorm 32x faster than PyTorch ops; attention 24-28x faster than naive and level with PyTorch's fused SDPA at 1-2K tokens (slower at 512) |
| **Structured output** (SmolLM2-360M, 30 extraction prompts) | - | **100% valid JSON, 100% schema match** (57% and 0% without the constraint); 94-100% of fields right; no speed cost |

The CPU run scored perplexity on 8,000 tokens and the GPU run on 20,000, so their baselines differ (42.18 and 37.73).
Speculative decoding gives exactly the same tokens as the target model alone in every run.

### Where the time goes on the GPU

Before Week 13, one request at a time was far below what the GPU can do: 21.8 tokens/s for
SmolLM2-360M and about 90 tokens/s for GPT-2 small (Hugging Face transformers was no faster). Each new
token runs hundreds of small GPU kernels, launched one by one from Python. The GPU finishes each in
microseconds and then waits for the next launch, so the step is bound by launch overhead, not by maths
or memory. That one cause explained three results:

- **Batching helps enormously** (41.8x at 64 prompts): a bigger batch costs almost nothing when the GPU
  spends most of each step waiting.
- **Continuous batching loses to static batching on the GPU** (1.3x vs 4.9x) while beating it on the
  CPU (2.5x vs 1.6x). The engine's paged attention loops over sequences in Python inside every layer,
  and the scheduler's bookkeeping runs between steps, so its launch count grows with every user.
- **Speculative decoding slows down.** The draft model has 30 layers to the target's 32, so drafting a
  token takes almost as many kernel launches as checking one.

**The fix for single requests: CUDA graphs (Week 13).** `servellm/cuda_graph.py` records a whole
decode step once and replays it with one launch. A replay repeats exactly what was recorded, so the
KV cache is allocated once at full size and written in place, and positions and the attention mask
are computed on the GPU from a start-position tensor. The prompt still runs normally; only the
decode steps replay. Results: GPT-2 decodes at 382 tokens/s (3.9x), SmolLM2-360M at 114.9 tokens/s
(5.3x, and 4.7x faster than Hugging Face), with exactly the same tokens.

**The fix for the engine (Week 14).** Continuous batching on the GPU had three per-sequence costs:
paged attention looped over sequences in Python inside every layer, every step copied one block table
per sequence to the GPU, and sampling did one `.item()` (a CPU-GPU sync) per sequence. Now sequences
that add one token are attended together in one batched call (block tables padded to one width, one
gather, a length mask), a step's inputs reach the GPU in one or two copies, and greedy tokens come
back in one transfer. That alone took continuous batching from 1.3x to 5.0x, past static batching.

Then CUDA graphs, the way vLLM does them. Only decode-only steps are recorded (most steps, once
prompts are in). The batch is padded to a fixed size (1, 2, 4 ... 64) and the block tables to a fixed
width (4, 8 ... 64 blocks), with one graph per pair, all sharing one memory pool. Padding rows write
into a spare "trash" block the block manager never hands out, so they can't touch real data. The
server records every graph at startup. Result: **11.8x** over one request at a time for GPT-2 (328 of
352 steps replayed), and the streaming server serves 16 users at 2,149 tokens/s, 5 ms between tokens,
up from 139 tokens/s and 113 ms before Week 14.

**Still to do:** speculative decoding still loses, now for a different reason. With launch overhead
gone, each step costs what reading the model's weights costs. A draft only 2.7x smaller than the target
spends most of what it saves: four draft steps plus one verify step cost more than the 3.2 tokens they
produce on average (57% of guesses accepted). It should pay off with a much bigger gap between the
models, such as SmolLM2-1.7B drafted by the 135M model.

### Reproduce

Every number comes from a script in this repo. Results land in `benchmarks/`; add `--device cuda` for the GPU.

| Question | Script | Result file |
| --- | --- | --- |
| How much does the KV cache speed up decoding? | `benchmark.py` | `benchmarks/kv_cache*.md` |
| How does throughput grow with batch size? | `benchmark_batch.py` | `benchmarks/batching_*.md` |
| Continuous vs static batching, paged memory, prefix caching | `bench_engine.py` | `benchmarks/engine_*.md` |
| Size and quality of int8 / int4 weights | `eval_perplexity.py` | `benchmarks/quantization_*.md` |
| Triton kernels vs PyTorch (GPU) | `bench_kernels.py` | `benchmarks/kernels.md` |
| Speculative decoding speedup | `benchmark_speculative.py` | `benchmarks/speculative*.md` |
| ServeLLM vs Hugging Face transformers | `compare_hf.py` | `benchmarks/vs_hf_*.md` |
| Latency and throughput with many users | `load_test.py --spawn weights/gpt2` | `benchmarks/load_test_*.md` |
| Does forcing JSON help a small model? Validity and extraction accuracy, with and without | `bench_structured.py` | `benchmarks/structured*.md` |

vLLM and llama.cpp comparisons: [docs/COMPARISON.md](docs/COMPARISON.md).

## Tests

    python -m pytest -v

108 tests. The 10 in `test_kernels.py`, 6 in `test_cuda_graph.py` and 6 in `test_engine_graphs.py`
need an NVIDIA GPU (and Triton, for the kernels); they are skipped without one.

- `test_parity.py`, `test_llama.py`: both models match Hugging Face's logits.
- `test_generation.py`: KV cache and batching never change the output.
- `test_engine.py`: the engine gives the same text however it batches, chunks, pages or preempts.
- `test_quant.py`: quantization error stays within half a quantization step.
- `test_speculative.py`: speculative decoding never changes the output.
- `test_kernels.py`: Triton kernels match PyTorch (GPU only).
- `test_server.py`: the API speaks OpenAI's format; streamed and normal replies match.
- `test_structured.py`: every path through the schema automaton is valid JSON for the schema; trie masks equal brute force.
- `test_structured_model.py`: with GPT-2, the engine and the API, constrained replies always parse and match the schema.
- `test_cuda_graph.py`: the static cache gives the same logits as the growing one (single and multi-token steps, rollback,
  grouped-query attention); graphed decoding and graphed speculative decoding give exactly the same tokens.
- `test_engine_graphs.py`: batched decode attention equals one-sequence-at-a-time; the graphed engine gives the same text
  as plain generation with padding rows, chunked prefill, preemption and sequences too long for a graph.

## Using a GPU

On Windows, double-click `setup_gpu.bat`. It reads your GPU and driver, installs the matching CUDA
build of PyTorch into the `servellm` environment (2.15 with CUDA 13.2 for RTX 20 / GTX 16 and newer
with driver 580+, otherwise 2.14 with CUDA 12.6), checks it with `check_gpu.py`, then installs Triton
for Windows (`triton-windows<3.9`) and runs the kernel tests. On Linux, install the CUDA build from
pytorch.org; Triton comes with it.

Then add `--device cuda` (and optionally `--dtype float16`) to any script or to `serve.py`, and
`--cuda-graph` to `generate.py` or `serve.py` to replay decode steps as CUDA graphs. Double-click
`run_checks_gpu.bat` to run the tests and every benchmark on the GPU, or `check_cuda_graphs.bat` /
`check_week14.bat` for the CUDA graph tests and benchmarks only. The Triton kernels
turn on automatically when Triton is installed.

## Layout

    servellm/        model code (model.py, llama.py), cache.py, generation.py, sampling.py,
                     quant.py, kernels.py, speculative.py, cuda_graph.py, server.py
    servellm/engine/ sequence.py, block_manager.py, paged_cache.py, scheduler.py, engine.py, graphs.py
    tests/           one file per feature
    benchmarks/      results written by the benchmark scripts
    docs/            architecture and comparison notes
    run_checks.bat, run_checks_gpu.bat, check_cuda_graphs.bat, check_week14.bat, setup_gpu.bat, check_gpu.py
                     one-click checks and GPU setup on Windows

## Status
- [x] Week 1: GPT-2 from scratch, outputs match Hugging Face
- [x] Week 2: sampling, KV cache, benchmark
- [x] Week 3: Llama-style model running SmolLM2
- [x] Week 4: batched generation; streaming OpenAI-compatible server
- [x] Week 5: continuous batching
- [x] Week 6: paged KV cache
- [x] Week 7: int8 / int4 quantization
- [x] Week 8: Triton kernels
- [x] Week 9: prefix caching, chunked prefill, load test
- [x] Week 10: speculative decoding; head-to-head comparisons
- [x] Week 11: engine-backed server
- [x] Week 12: structured output (JSON schema)
- [x] Week 13: CUDA graphs for single-request and speculative decoding
- [x] Week 14: batched paged attention and CUDA graphs for the continuous-batching engine

## Structured output example

    python generate.py "Priya is a 24-year-old data analyst from Pune who knows SQL and Python." ^
        --model weights/smollm2 --chat --json-schema examples/person.json

Or through the API, exactly like OpenAI's:

    {"messages": [...], "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {...}}}}
