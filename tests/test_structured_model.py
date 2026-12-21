"""Structured output end to end with a real model and tokenizer (GPT-2: small and fast)."""
import json
from pathlib import Path

import pytest
import torch

from servellm.engine import Engine, SamplingParams
from servellm.generation import stream
from servellm.loader import load_model
from servellm.structured import make_constraint, validate
from servellm.tokenizer import Tokenizer

GPT2 = "weights/gpt2"
pytestmark = pytest.mark.skipif(not Path(GPT2, "model.safetensors").exists(), reason="run: python download_model.py gpt2")

SMALL = {"type": "object",
         "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer"}, "color": {"enum": ["red", "green", "blue"]},
                        "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 3}},
         "required": ["ok", "count", "color", "tags"]}


@pytest.fixture(scope="module")
def gpt2():
    return load_model(GPT2), Tokenizer(GPT2)


def run(model, tok, prompt, constraint, **kw):
    ids = torch.tensor([tok.encode(prompt)])
    return [int(t) for t in stream(model, ids, 80, constraint=constraint, **kw)]


def test_token_strings_concatenate_to_the_decoded_text(gpt2):
    _, tok = gpt2
    ids = tok.encode('{"name": "Zoë", "list": [1, 2.5, true], "s": "tab\\there"}')
    strings = tok.vocab_strings()
    assert "".join(strings[i] for i in ids) == tok.decode(ids)


def test_greedy_and_sampled_outputs_are_always_valid(gpt2):
    model, tok = gpt2
    for seed in [None, 0, 1, 2, 3]:
        c = make_constraint(SMALL, tok)
        kw = {} if seed is None else {"temperature": 1.0, "generator": torch.Generator().manual_seed(seed)}
        out = run(model, tok, "Here is a JSON object describing the settings:\n", c, **kw)
        assert c.done, tok.decode(out)
        assert validate(json.loads(tok.decode(out)), SMALL)


def test_json_object_mode(gpt2):
    model, tok = gpt2
    c = make_constraint(None, tok)
    out = run(model, tok, 'The API returned {"user": ', c, temperature=0.8, generator=torch.Generator().manual_seed(4))
    text = tok.decode(out)
    if c.done:                                      # finished: must be a JSON object
        assert isinstance(json.loads(text), dict)
    else:                                           # ran out of tokens: still a valid prefix
        assert c.state is not None


def test_engine_batches_constrained_and_free_requests_together(gpt2):
    model, tok = gpt2
    engine = Engine(model, kv_cache_mb=32)
    c = make_constraint(SMALL, tok)
    prompts = [tok.encode(p) for p in ["Settings as JSON:", "Another config:", "The sky is"]]
    params = [SamplingParams(max_tokens=80, constraint=c), SamplingParams(max_tokens=80, constraint=c),
              SamplingParams(max_tokens=10)]
    outs = engine.generate(prompts, params)
    for out in outs[:2]:                            # each sequence got its own copy of the constraint
        assert validate(json.loads(tok.decode(out)), SMALL)
    assert c.text == ""                             # the template itself was never advanced
    assert len(outs[2]) == 10


def test_server_response_format(gpt2):
    from fastapi.testclient import TestClient
    from servellm.server import create_app
    client = TestClient(create_app(GPT2))
    req = {"messages": [{"role": "user", "content": "Give me the settings."}], "max_tokens": 80, "temperature": 0,
           "response_format": {"type": "json_schema", "json_schema": {"name": "settings", "schema": SMALL}}}
    body = client.post("/v1/chat/completions", json=req).json()
    content = body["choices"][0]["message"]["content"]
    assert validate(json.loads(content), SMALL) and body["choices"][0]["finish_reason"] == "stop"
    streamed = client.post("/v1/chat/completions", json={**req, "stream": True}).text
    chunks = [json.loads(l[6:]) for l in streamed.splitlines() if l.startswith("data: {")]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == content
    bad = {**req, "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "date"}}}}
    assert client.post("/v1/chat/completions", json=bad).status_code == 400
    assert client.post("/v1/chat/completions", json={**req, "response_format": {"type": "xml"}}).status_code == 400
