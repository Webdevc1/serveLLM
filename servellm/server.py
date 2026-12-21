"""OpenAI-compatible HTTP server on top of the continuous-batching engine.

One background thread runs engine.step() in a loop. Each HTTP request adds a sequence and
reads its tokens from a queue, so many users share every forward pass.
"""
import json
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .engine import Engine, SamplingParams, StepEvent
from .loader import load_model
from .structured import SchemaError, make_constraint
from .tokenizer import Detokenizer, Tokenizer


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message]
    max_tokens: int = Field(256, ge=1)
    temperature: float = Field(1.0, ge=0)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)
    seed: int | None = None
    stream: bool = False
    response_format: dict | None = None    # {"type": "json_object"} or {"type": "json_schema", "json_schema": {"schema": {...}}}


class EngineLoop:
    """Runs the engine on a background thread; requests talk to it through queues."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.queues = {}
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, prompt, params):
        q = queue.Queue()
        with self.lock:
            seq = self.engine.add_request(prompt, params)
            self.queues[seq.id] = q
        self.wake.set()
        return seq, q

    def abort(self, seq):
        with self.lock:
            self.engine.abort(seq)
            self.queues.pop(seq.id, None)

    def _run(self):
        while True:
            with self.lock:
                busy = self.engine.has_work()
            if not busy:
                self.wake.wait()
                self.wake.clear()
                continue
            try:
                with self.lock:
                    events = self.engine.step()
            except Exception:
                traceback.print_exc()
                with self.lock:
                    for seq in list(self.engine.scheduler.running) + list(self.engine.scheduler.waiting):
                        self.engine.abort(seq)
                    events = [StepEvent(sid, None, True, "error") for sid in self.queues]
            for ev in events:
                q = self.queues.get(ev.seq_id)
                if q is not None:
                    q.put(ev)
                if ev.finished:
                    self.queues.pop(ev.seq_id, None)


def create_app(model_path: str, device="cpu", dtype="float32", quantize=None,
               kv_cache_mb=256, max_batch_tokens=512, cuda_graphs=False) -> FastAPI:
    model = load_model(model_path, dtype=dtype, device=device, quantize=quantize)
    tok = Tokenizer(model_path)
    model_name = Path(model_path).name
    engine = Engine(model, kv_cache_mb=kv_cache_mb, max_batch_tokens=max_batch_tokens, cuda_graphs=cuda_graphs)
    engine.capture_graphs()                      # Week 14: record decode graphs before serving anyone
    loop = EngineLoop(engine)
    app = FastAPI(title="ServeLLM")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.get("/metrics")
    def metrics():
        return loop.engine.stats()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "servellm"}]}

    def structured(req, messages):
        """OpenAI-style response_format -> (constraint or None, messages with a JSON instruction)."""
        rf = req.response_format or {"type": "text"}
        kind = rf.get("type", "text")
        if kind == "text":
            return None, messages
        if kind not in ("json_object", "json_schema"):
            raise HTTPException(400, f"response_format type {kind!r} is not supported")
        schema = None
        if kind == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema")
            if not isinstance(schema, dict):
                raise HTTPException(400, "response_format.json_schema.schema must be a JSON schema object")
        try:
            constraint = make_constraint(schema, tok)
        except SchemaError as e:
            raise HTTPException(400, f"unsupported JSON schema: {e}")
        # The mask guarantees valid JSON; telling the model the schema makes the CONTENT good too.
        hint = "Reply with JSON only." if schema is None else \
            "Reply with JSON only, matching this JSON schema: " + json.dumps(schema)
        if messages and messages[0]["role"] == "system":
            messages = [{"role": "system", "content": messages[0]["content"] + "\n\n" + hint}] + messages[1:]
        else:
            messages = [{"role": "system", "content": hint}] + messages
        return constraint, messages

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        constraint, messages = structured(req, [m.model_dump() for m in req.messages])
        prompt_ids = tok.encode(tok.format_chat(messages))
        if len(prompt_ids) >= model.max_len:
            raise HTTPException(400, f"Prompt is {len(prompt_ids)} tokens; the limit is {model.max_len - 1}")
        params = SamplingParams(max_tokens=min(req.max_tokens, model.max_len - len(prompt_ids)),
                                temperature=req.temperature, top_k=req.top_k, top_p=req.top_p, seed=req.seed,
                                stop_token_ids=(tok.eos_id,) if tok.eos_id is not None else (),
                                constraint=constraint)
        try:
            seq, q = loop.submit(prompt_ids, params)
        except ValueError as e:
            raise HTTPException(400, str(e))
        cid, created, state = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), {}

        def pieces():
            detok = Detokenizer(tok)
            state.update(prompt_tokens=len(prompt_ids), completion_tokens=0, finish_reason="stop")
            try:
                while True:
                    ev = q.get()
                    if ev.token is not None:
                        state["completion_tokens"] += 1
                        piece = detok.push(ev.token)
                        if piece:
                            yield piece
                    if ev.finished:
                        state["finish_reason"] = ev.finish_reason
                        return
            finally:
                if seq.status != "finished":      # client went away: free its cache
                    loop.abort(seq)

        if not req.stream:
            text = "".join(pieces())
            return {
                "id": cid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": state["finish_reason"]}],
                "usage": {"prompt_tokens": state["prompt_tokens"], "completion_tokens": state["completion_tokens"],
                          "total_tokens": state["prompt_tokens"] + state["completion_tokens"]},
            }

        def events():
            def chunk(delta, finish=None):
                body = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return f"data: {json.dumps(body)}\n\n"
            yield chunk({"role": "assistant"})
            for piece in pieces():
                yield chunk({"content": piece})
            yield chunk({}, state["finish_reason"])
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app
