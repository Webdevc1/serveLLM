# ServeLLM

[![tests](https://github.com/Webdevc1/serveLLM/actions/workflows/tests.yml/badge.svg)](https://github.com/Webdevc1/serveLLM/actions/workflows/tests.yml)

An LLM inference engine built from scratch in PyTorch: the model maths, the KV cache, a
continuous-batching scheduler, a paged KV cache with prefix caching, quantization, Triton
kernels (including PagedAttention), CUDA graphs, speculative decoding, structured JSON output,
and an OpenAI-compatible streaming API. Every optimization is tested to leave the output
unchanged and benchmarked to show what it buys.

![ServeLLM answering one user, then eight users at once](docs/demo.gif)

A real recording: SmolLM2-360M in float16 with CUDA graphs, served by `serve.py` on an RTX 4060
laptop. `demo_record.py` logs when each token reached the client and `docs/render_demo.py` draws it
at that moment. One user: 53 tokens in 0.38 s. Eight users at once: 292 tokens in 0.54 s. It is a
360M-parameter model, so the answers are simple; the speed is the point.

## Features

| Area | What's implemented | Week |
| --- | --- | --- |
| Models | GPT-2, Llama-style models (RoPE, RMSNorm, SwiGLU, grouped-query attention) and Qwen3 (QK norm), outputs match Hugging Face | 1, 3, 16 |
| Decoding | KV cache; greedy, temperature, top-k, top-p, seeded sampling | 2 |
| Batching | Static batching with padding masks; continuous batching with chunked prefill | 4, 5, 9 |
| Memory | Paged KV cache (block tables), preemption with recompute, prefix caching | 6, 9 |
| Speed | int8 / int4 weight-only quantization; Triton kernels (RMSNorm, SwiGLU, FlashAttention-style attention) | 7, 8 |
| Latency | Speculative decoding (exact for greedy and sampling) | 10 |
| Serving | OpenAI-compatible `/v1/chat/completions`, streaming over SSE, `/metrics` | 4, 11 |
| Structured output | Replies guaranteed to be valid JSON matching a JSON schema (`response_format`): schema compiled to an automaton, vocabulary trie, cached token masks | 12 |
| Tool calls | The model decides to talk or to call a tool; a call always names a real tool and its arguments always fit | 16 |
| Ollama's API | `/api/chat`, `/api/tags`, `/api/ps`: programs written for Ollama only need another address. An idle model leaves the GPU and comes back at the next request | 16 |
| Launch overhead | CUDA graphs: each decode step recorded once and replayed with one launch (static KV cache; positions and masks computed on the GPU), for plain and speculative decoding | 13 |
| Engine on the GPU | Batched paged attention for decoding sequences; CUDA graphs for the engine's decode steps (padded batch sizes, a trash block for padding rows, one shared memory pool) | 14 |
| Kernels and precision | PagedAttention Triton kernel that reads KV blocks in place through the block tables; float16 end to end; speculative decoding with a 1.7B target; tests on every push (GitHub Actions) | 15 |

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
`run_checks_gpu.bat` on the GPU; `check_final.bat` reruns the GPU ones with the PagedAttention kernel and
in float16. The numbers below are copied from the files they write in `benchmarks/` (GPU files end in
`_cuda`, half-precision ones in `_fp16`).

| What | CPU | GPU (RTX 4060 Laptop) |
| --- | --- | --- |
| **KV cache**: decode speed vs recomputing the whole sequence | 7.3x faster (256-token prompt) | 3.2x faster (512-token prompt) |
| **CUDA graphs**: one request at a time, vs the KV cache alone | - | GPT-2: 99 to **382 tokens/s (3.9x)**, 538-622 tokens/s in float16; SmolLM2-360M: 21.8 to **114.9 tokens/s (5.3x)**, **163.4** in float16 |
| **Batching**: total throughput vs one prompt | 5.2x at 16 prompts | 17.8x at 16, **62.0x at 64** (5,095 tokens/s); float16: 5,392 tokens/s at 64 |
| **Engine**: static batching vs one request at a time | 1.6x | 4.6x; float16 4.9x |
| **Engine**: continuous batching vs one request at a time | **2.5x** | 7.4x; **16.7x with CUDA graphs** (1,360 tokens/s); float16 with graphs **24.2x (2,011 tokens/s)**. SmolLM2-360M, float16: 5.5x, **22.6x** with graphs |
| **Paged KV cache**: peak memory vs reserving the max length per request | 58.5 MB vs 576 MB | 82.1 MB vs 576 MB (41.1 MB vs 288 MB in float16) |
| **Prefix caching**: requests sharing a system prompt | 78% of prompt tokens reused, 1.25 s to 0.83 s | 88% reused, 0.39 s to 0.25 s |
| **int8 weights** (GPT-2) | 475 MB to 232 MB, perplexity unchanged | same, perplexity -0.1% |
| **int4 weights** (GPT-2) | 194 MB, perplexity +17.4% | 194 MB, perplexity +19.4% |
| **Speculative decoding**, SmolLM2-360M drafted by SmolLM2-135M | 0.78-0.87x, slower | 0.60-0.71x; with CUDA graphs 92-103 tokens/s, below the graphed target alone (114) |
| **Speculative decoding**, SmolLM2-1.7B drafted by SmolLM2-135M (float16) | - | 0.36-0.51x without graphs; with CUDA graphs **80.7 tokens/s, 1.39x the graphed target alone** (57.9) and 2.75x the plain target (29.4) ([why](#week-15-a-pagedattention-kernel-half-precision-and-a-draft-that-pays)) |
| **vs Hugging Face transformers** (SmolLM2-360M, batch 1) | 8.4 vs 8.7 tokens/s, identical tokens | 21.8 vs 24.4 tokens/s; **114.9 with CUDA graphs, 4.7x faster than Hugging Face**; float16: **163.4 vs 23.3 tokens/s (7.0x)**; identical tokens in both |
| **Load test** (streaming API, GPT-2) | 27.9 to 77.4 tokens/s from 1 to 8 users | 1 to 16 users: 67.7 to 849.9 tokens/s; with CUDA graphs 269.9 to **2,148.8 tokens/s**, 5 ms between tokens; float16 with graphs: **2,674 tokens/s at 16 users** (3 ms between tokens), 2,873 at 64 (13 ms) |
| **Triton kernels** (fp16) | - | **PagedAttention decode 10.7x faster** than gathering the blocks first (32 sequences of 64-1,024 tokens); RMSNorm 44x faster than PyTorch ops; attention 22-27x faster than naive at 1-2K tokens (9x at 512) and level with PyTorch's fused SDPA (0.9-1.1x) |
| **Structured output** (SmolLM2-360M, 30 extraction prompts) | - | **100% valid JSON, 100% schema match** (57% and 0% without the constraint); 94-100% of fields right; no speed cost |

The CPU run scored perplexity on 8,000 tokens and the GPU run on 20,000, so their baselines differ (42.18 and 37.73).
Speculative decoding gives exactly the same tokens as the target model alone in every float32 run and in the
float16 runs without CUDA graphs. The float16 1.7B runs with graphs differ from it because half precision
tipped a near-tie (end of the Week 15 section).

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
server records every graph at startup. Result at the end of Week 14: **11.8x** over one request at a
time for GPT-2 (328 of 352 steps replayed), and the streaming server served 16 users at 2,149 tokens/s,
5 ms between tokens, up from 139 tokens/s and 113 ms before Week 14.

That left speculative decoding losing for a new reason. With launch overhead gone, each step costs what
reading the model's weights costs, and a draft only 2.7x smaller than the target spends most of what it
saves: four draft steps plus one verify step cost more than the 3.2 tokens they produce on average.

### Week 15: a PagedAttention kernel, half precision, and a draft that pays

**PagedAttention kernel.** Week 14's batched decode attention still copied every sequence's KV blocks
into one padded tensor before attending. `kernels.paged_decode_attention` skips the copy: one Triton
program per (sequence, KV head) walks that sequence's block table, loads each 16-token block where it
sits, and keeps a running (online) softmax, handling all the query heads that share the KV head at
once. For 32 sequences of 64 to 1,024 tokens, decode attention drops from 2.45 ms to 0.23 ms (10.7x).
In the float32 engine, continuous batching went from 510 to 605 tokens/s and the graphed engine from
1,206 to 1,360 tokens/s. (The one-request baseline ran slower in this run, 81 vs 103 tokens/s, so
compare those tokens/s rather than the 7.4x and 16.7x ratios.) Because the kernel takes block tables of
any length, the engine records one graph per batch size instead of one per batch size and table width,
and graphed sequences can reach 2,048 tokens instead of 1,024 when the model's context allows.

**Half precision.** float16 halves the bytes of every weight and cached key/value. Without CUDA graphs
it changes almost nothing (GPT-2, one request: 96 tokens/s vs 99), because launches, not bytes, are the
limit there. With graphs it pays: the GPT-2 engine reaches 2,011 tokens/s (24.2x one request at a
time), SmolLM2-360M decodes one request at 163 tokens/s (7.0x Hugging Face, identical tokens), and the
streaming server gives 16 users 2,674 tokens/s with 3 ms between tokens.

**A draft that pays.** SmolLM2-1.7B has 24 layers and 3.4 GB of float16 weights; the 135M draft has 30
layers and 0.27 GB. Without graphs each draft token costs more kernel launches than a whole verify pass
of the target, so speculative decoding runs at 0.36-0.51x. With graphs the launches are gone and each
step costs its memory reads, where the draft is about 12x cheaper. Now guessing pays: with 2 guesses
per round, 61% are accepted, each target pass yields 2.22 tokens, and decoding runs at **80.7 tokens/s,
1.39x the graphed target alone** (57.9). Reading 3.4 GB per token at the RTX 4060 Laptop's 256 GB/s caps
one-token-at-a-time decoding near 75 tokens/s; speculative decoding gets past that ceiling because one
read of the weights yields more than one token.

**Same output?** Every float32 run, and the float16 runs on SmolLM2-360M, match token for token. On the
1.7B model in float16, the graphed target alone differs from the plain run on one of the three prompts,
from token 55 of 96, and the graphed speculative runs check their guesses with that same graphed target.
`check_divergence.py` shows why the target parts: at that token the model's top two choices (" it" and
" a") scored 0.016 apart, one float16 rounding step, while the median gap between first and second choice
across that answer is 4.16. The graphed and plain paths add the same numbers in a
different order, and in half precision that rounding tipped a near-tie. The plain path agrees with a full
recompute without any cache, and speculative decoding without graphs matches it exactly, so speculation
itself changes nothing ([result](benchmarks/divergence_smollm2-1.7b_cuda_fp16.md)).

### Week 16: a brain for a desktop assistant

[Alcom](https://github.com/Webdevc1/alcom-desktop-mate), a desktop mate that takes spoken orders, can now think with ServeLLM
instead of Ollama. That needed four things:

- **Tool calls.** The model writes freely until it writes `<tool_call>`. From there a grammar takes over: an `anyOf` of
  `{"name": "open_app", "arguments": {...}}` objects told apart by their first property, so the name picks which arguments
  are allowed. A random, untrained model already makes only valid calls (`tests/test_tools.py`). Whether it is the *right*
  call is up to the model.
- **Qwen3**, which is trained to use tools. The only new piece is QK norm: an RMSNorm on every head's queries and keys.
- **Loading without a second copy.** The model is built without memory (PyTorch's `meta` device) and each tensor is read from
  disk straight to the GPU. Before, a 1.7B model was built in float32 in RAM first, about 10 GB of it.
- **Letting go of the GPU.** After `--keep-alive` without a request, or when asked, the model, the KV cache and the CUDA graphs
  are dropped. The next request loads them again.

    python download_model.py qwen3-1.7b
    python serve.py --model weights/qwen3-1.7b --device cuda --dtype float16 --cuda-graph --kv-cache-mb 768 --max-seqs 4 --lazy --keep-alive 30m

Random models also found a bug in Week 12's grammar: `9e999` is valid JSON, but every parser reads it as infinity. Positive
exponents now stop at two digits.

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
| Where do two decoding paths part, and was it a near-tie? (GPU) | `check_divergence.py` | `benchmarks/divergence_*.md` |

vLLM and llama.cpp comparisons: [docs/COMPARISON.md](docs/COMPARISON.md).

## Tests

    python -m pytest -v

152 tests. The 17 in `test_kernels.py`, 6 in `test_cuda_graph.py` and 6 in `test_engine_graphs.py`
need an NVIDIA GPU (and Triton, for the kernels); they are skipped without one. GitHub Actions runs the
rest on every push (the badge at the top); the GPU ones were run on the RTX 4060 with `check_final.bat`.

- `test_parity.py`, `test_llama.py`: both models match Hugging Face's logits.
- `test_generation.py`: KV cache and batching never change the output.
- `test_engine.py`: the engine gives the same text however it batches, chunks, pages or preempts.
- `test_quant.py`: quantization error stays within half a quantization step.
- `test_speculative.py`: speculative decoding never changes the output.
- `test_kernels.py`: Triton kernels match PyTorch, including PagedAttention over ragged block tables (GPU only).
- `test_server.py`: the API speaks OpenAI's format; streamed and normal replies match.
- `test_structured.py`: every path through the schema automaton is valid JSON for the schema; trie masks equal brute force.
- `test_structured_model.py`: with GPT-2, the engine and the API, constrained replies always parse and match the schema.
- `test_qwen3.py`: logits, cache and engine match Hugging Face's Qwen3 on small random models.
- `test_tools.py`: every tool call is valid whatever the model writes; Ollama's API; the model leaves the GPU and comes back.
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
`run_checks_gpu.bat` to run the tests and every benchmark on the GPU, `check_cuda_graphs.bat` /
`check_week14.bat` for the CUDA graph tests and benchmarks only, or `check_final.bat` for the
PagedAttention kernel, float16, the 1.7B speculative run and the demo recording. The Triton kernels
turn on automatically when Triton is installed.

## Layout

    servellm/        model code (model.py, llama.py), cache.py, generation.py, sampling.py,
                     quant.py, kernels.py, speculative.py, cuda_graph.py, server.py
    servellm/engine/ sequence.py, block_manager.py, paged_cache.py, scheduler.py, engine.py, graphs.py
    tests/           one file per feature
    benchmarks/      results written by the benchmark scripts
    docs/            architecture and comparison notes; demo.gif, drawn by render_demo.py from demo_trace.json
    demo_record.py   records the demo: starts serve.py, times every streamed token
    run_checks.bat, run_checks_gpu.bat, check_cuda_graphs.bat, check_week14.bat, check_final.bat,
    setup_gpu.bat, check_gpu.py
                     one-click checks and GPU setup on Windows
    .github/workflows/tests.yml   runs the tests on every push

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
- [x] Week 15: PagedAttention Triton kernel, float16, speculative decoding that beats the target, CI, demo
- [x] Week 16: tool calls, Qwen3, Ollama's API, low-memory loading, sleeping when idle (not measured on the GPU yet)

## Structured output example

    python generate.py "Priya is a 24-year-old data analyst from Pune who knows SQL and Python." ^
        --model weights/smollm2 --chat --json-schema examples/person.json

Or through the API, exactly like OpenAI's:

    {"messages": [...], "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {...}}}}
