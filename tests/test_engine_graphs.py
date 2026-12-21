"""Week 14: batched paged attention and CUDA graphs in the engine must not change the output.

The batched attention is plain PyTorch, so it is checked on the CPU against the one-sequence-
at-a-time version. Recording and replaying graphs needs an NVIDIA GPU.
"""
import copy

import pytest
import tiktoken
import torch

from servellm.engine import Engine, SamplingParams
from servellm.engine.paged_cache import PagedContext, PagedKVCache
from servellm.generation import generate
from servellm.weights import load_gpt2

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


# ---------------------------------------------------------------- batched attention (CPU)

def make_step():
    """A paged cache full of random keys/values, three sequences adding one token each."""
    torch.manual_seed(0)
    kv = PagedKVCache(1, num_blocks=20, block_size=4, n_kv_heads=2, head_dim=8, dtype=torch.float32, device="cpu")
    kv.k[0].normal_()
    kv.v[0].normal_()
    lens = [3, 9, 14]                                       # tokens each sequence attends over
    tables = [[5], [2, 7, 11], [0, 1, 3, 4]]               # its blocks, in order
    slots = torch.tensor([t[(n - 1) // 4] * 4 + (n - 1) % 4 for t, n in zip(tables, lens)])
    q = torch.randn(1, 4, 3, 8)                             # 4 query heads share 2 K/V heads
    k, v = torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8)
    width = max(len(t) for t in tables)
    padded = torch.tensor([t + [0] * (width - len(t)) for t in tables])
    one_at_a_time = [(i, 1, n, torch.tensor(t)) for i, (n, t) in enumerate(zip(lens, tables))]
    return kv, slots, q, k, v, padded, torch.tensor(lens), one_at_a_time


def test_batched_decode_attention_equals_one_at_a_time():
    kv, slots, q, k, v, tables, lens, seqs = make_step()
    pos = torch.zeros(1, 3, dtype=torch.long)               # (only the model reads positions)
    want = PagedContext(kv, pos, slots, seqs).attend(0, q, k, v)
    got = PagedContext(kv, pos, slots, [], decode=(torch.arange(3), tables, lens), decode_only=True).attend(0, q, k, v)
    assert (want - got).abs().max().item() < 1e-5


def test_mixed_step_decode_rows_and_chunks():
    """Some sequences one at a time, the rest batched, in the same step."""
    kv, slots, q, k, v, tables, lens, seqs = make_step()
    pos = torch.zeros(1, 3, dtype=torch.long)
    want = PagedContext(kv, pos, slots, seqs).attend(0, q, k, v)
    rows = torch.tensor([1, 2])
    got = PagedContext(kv, pos, slots, seqs[:1], decode=(rows, tables[1:], lens[1:])).attend(0, q, k, v)
    assert (want - got).abs().max().item() < 1e-5


# ---------------------------------------------------------------- engine with graphs (GPU)

PROMPTS = ["The capital of India is", "Hello, my name is",
           "In 1969, the first person to walk on the moon was", "def fibonacci(n):"]


def enc(text):
    return tiktoken.get_encoding("gpt2").encode(text)


@pytest.fixture(scope="module")
def gpu_model():
    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA GPU")
    return copy.deepcopy(load_gpt2()[0]).cuda()


@pytest.fixture(scope="module")
def reference(gpu_model):
    out = {}
    for p in PROMPTS + ["Once upon a time", "The weather today"]:
        ids = torch.tensor([enc(p)], device="cuda")
        out[p] = generate(gpu_model, ids, 12)[0, ids.shape[1]:].tolist()
    return out


def run(engine, prompts, max_tokens=12):
    return engine.generate([enc(p) for p in prompts], SamplingParams(max_tokens=max_tokens))


@needs_gpu
def test_graphed_engine_matches_plain_generation(gpu_model, reference):
    eng = Engine(gpu_model, cuda_graphs=True)
    assert run(eng, PROMPTS) == [reference[p] for p in PROMPTS]
    assert eng.stats()["graph_replays"] > 0


@needs_gpu
def test_padding_rows_do_not_leak(gpu_model, reference):
    """6 sequences run as a padded batch of 8: the 2 padding rows write only to the trash block."""
    prompts = PROMPTS + ["Once upon a time", "The weather today"]
    eng = Engine(gpu_model, cuda_graphs=True)
    eng.capture_graphs()
    assert run(eng, prompts) == [reference[p] for p in prompts]


@needs_gpu
def test_graphs_with_chunked_prefill(gpu_model, reference):
    eng = Engine(gpu_model, max_batch_tokens=5, cuda_graphs=True)
    assert run(eng, PROMPTS) == [reference[p] for p in PROMPTS]


@needs_gpu
def test_graphs_with_preemption(gpu_model, reference):
    eng = Engine(gpu_model, num_blocks=8, block_size=4, cuda_graphs=True)
    assert run(eng, PROMPTS) == [reference[p] for p in PROMPTS]
    assert eng.stats()["preemptions"] > 0


@needs_gpu
def test_sequences_too_long_for_a_graph_fall_back(gpu_model, reference):
    eng = Engine(gpu_model, cuda_graphs=True, graph_max_tokens=16)   # longer sequences: no graph
    assert run(eng, PROMPTS) == [reference[p] for p in PROMPTS]
    st = eng.stats()
    assert 0 < st["graph_replays"] < st["steps"]


@needs_gpu
def test_graphs_and_no_graphs_agree_on_a_bigger_batch(gpu_model):
    prompts = [f"Request number {i} asks about" for i in range(20)]
    plain = run(Engine(gpu_model), prompts, max_tokens=20)
    graphed = run(Engine(gpu_model, cuda_graphs=True), prompts, max_tokens=20)
    assert plain == graphed
