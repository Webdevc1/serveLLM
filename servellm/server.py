"""OpenAI-compatible HTTP server on top of the continuous-batching engine.

One background thread runs engine.step() in a loop. Each HTTP request adds a sequence and
reads its tokens from a queue, so many users share every forward pass.

It also speaks Ollama's API (/api/chat and friends), so a program written for Ollama only needs
another address. Like Ollama it can let go of the GPU: after keep_alive without a request, or when
told to, the model leaves the GPU, and the next request brings it back.
"""
import gc
import json
import queue
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .engine import Engine, SamplingParams, StepEvent
from .loader import load_model
from .structured import AfterTrigger, SchemaError, make_constraint, tool_schema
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


class OllamaChat(BaseModel):
    """The part of Ollama's /api/chat that programs use. Options it doesn't know are ignored."""
    model: str | None = None
    messages: list[dict]
    tools: list[dict] | None = None
    format: dict | str | None = None       # "json", or a JSON schema
    options: dict | None = None            # temperature, num_predict, top_k, top_p, seed
    stream: bool = True
    keep_alive: str | float | None = None


def seconds(keep_alive, default):
    """Ollama's "30m", "10s", 300, 0 or -1 (forever) -> seconds, or None for forever."""
    if keep_alive is None or keep_alive == "":
        return default
    text = str(keep_alive).strip()
    unit = {"s": 1, "m": 60, "h": 3600}.get(text[-1])
    try:
        n = float(text[:-1]) * unit if unit else float(text)
    except ValueError:
        return default
    return None if n < 0 else n


class EngineLoop:
    """Runs the engine on a background thread; requests talk to it through queues.

    build() makes the engine. It runs at the first request (or load()), and again after unload()."""

    def __init__(self, build, keep_alive=None):
        self.build, self.engine = build, None
        self.keep_alive, self.last_used = keep_alive, time.monotonic()      # None = stay loaded forever
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.queues = {}
        self.loads = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _load(self):                                 # with the lock held
        if self.engine is None:
            self.engine = self.build()
            self.loads += 1
        self.last_used = time.monotonic()

    def load(self):
        with self.lock:
            self._load()
            return self.engine

    def _unload(self):                               # with the lock held
        if self.engine is None or self.engine.has_work():
            return False
        self.engine = None
        gc.collect()                                 # the model, the KV cache and the CUDA graphs point at each other
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def unload(self):
        with self.lock:
            return self._unload()

    def submit(self, prompt, params):
        q = queue.Queue()
        with self.lock:
            self._load()
            seq = self.engine.add_request(prompt, params)
            self.queues[seq.id] = q
        self.wake.set()
        return seq, q

    def abort(self, seq):
        with self.lock:
            if self.engine is not None:
                self.engine.abort(seq)
            self.queues.pop(seq.id, None)

    def _run(self):
        while True:
            with self.lock:
                busy = self.engine is not None and self.engine.has_work()
                if busy:
                    self.last_used = time.monotonic()
                elif self.keep_alive is not None and time.monotonic() - self.last_used >= self.keep_alive:
                    self._unload()
                idle = None if self.keep_alive is None or self.engine is None else max(0.05, self.last_used + self.keep_alive - time.monotonic())
            if not busy:
                self.wake.wait(idle)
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
               kv_cache_mb=256, max_batch_tokens=512, cuda_graphs=False, max_seqs=64,
               keep_alive=None, lazy=False) -> FastAPI:
    """keep_alive: seconds without a request before the model leaves the GPU (None = never).
    lazy: load the model at the first request instead of now."""
    tok = Tokenizer(model_path)
    model_name = Path(model_path).name

    def build():
        model = load_model(model_path, dtype=dtype, device=device, quantize=quantize)
        engine = Engine(model, kv_cache_mb=kv_cache_mb, max_batch_tokens=max_batch_tokens, cuda_graphs=cuda_graphs, max_seqs=max_seqs)
        engine.capture_graphs()                  # Week 14: record decode graphs before serving anyone
        return engine

    loop = EngineLoop(build, keep_alive)
    if not lazy:
        loop.load()
    app = FastAPI(title="ServeLLM")

    def start(prompt_ids, params):
        """Hands a prompt to the engine. Returns (its text, piece by piece; what there is to know afterwards)."""
        limit = loop.load().model.max_len
        if len(prompt_ids) >= limit:
            raise ValueError(f"Prompt is {len(prompt_ids)} tokens; the limit is {limit - 1}")
        params.max_tokens = min(params.max_tokens, limit - len(prompt_ids))
        params.stop_token_ids = (tok.eos_id,) if tok.eos_id is not None else ()
        seq, q = loop.submit(prompt_ids, params)
        state = {"prompt_tokens": len(prompt_ids), "completion_tokens": 0, "finish_reason": "stop"}

        def pieces():
            detok = Detokenizer(tok)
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
        return pieces(), state

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name, "loaded": loop.engine is not None}

    @app.get("/metrics")
    def metrics():
        return {"loaded": False} if loop.engine is None else {"loaded": True, **loop.engine.stats()}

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
        try:
            pieces, state = start(tok.encode(tok.format_chat(messages)),
                                  SamplingParams(max_tokens=req.max_tokens, temperature=req.temperature, top_k=req.top_k,
                                                 top_p=req.top_p, seed=req.seed, constraint=constraint))
        except ValueError as e:
            raise HTTPException(400, str(e))
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

        if not req.stream:
            text = "".join(pieces)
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
            for piece in pieces:
                yield chunk({"content": piece})
            yield chunk({}, state["finish_reason"])
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    # ---- Ollama's API ----
    def about():
        size = sum(f.stat().st_size for f in Path(model_path).glob("*.safetensors"))
        return {"name": model_name, "model": model_name, "size": size, "details": {"format": "safetensors", "quantization_level": f"int{quantize}" if quantize else dtype}}

    def refuse(status, text):                     # Ollama's clients read the reason from "error"
        return JSONResponse({"error": text}, status)

    @app.get("/api/tags")
    def tags():
        return {"models": [about()]}

    @app.get("/api/ps")
    def ps():
        return {"models": [] if loop.engine is None else [{**about(), "size_vram": 0 if device == "cpu" else about()["size"]}]}

    @app.post("/api/generate")
    def generate(req: dict):
        """Only what Ollama uses an empty prompt for: load the model now, or (keep_alive 0) let go of it."""
        if req.get("prompt"):
            return refuse(400, "use /api/chat")
        if seconds(req.get("keep_alive"), 1) == 0:
            return {"model": model_name, "response": "", "done": True, "done_reason": "unload" if loop.unload() else "busy"}
        loop.load()
        return {"model": model_name, "response": "", "done": True, "done_reason": "load"}

    @app.post("/api/chat")
    def ollama_chat(req: OllamaChat):
        began, opt = time.perf_counter(), req.options or {}
        if req.keep_alive is not None:
            loop.keep_alive = seconds(req.keep_alive, loop.keep_alive)
        messages, constraint = req.messages, None
        try:
            if req.tools:
                constraint = AfterTrigger("<tool_call>", make_constraint(tool_schema(req.tools), tok))
            elif req.format:
                schema = req.format if isinstance(req.format, dict) else None
                constraint, messages = structured(ChatRequest(messages=[Message(role=m["role"], content=m.get("content") or "") for m in messages], response_format=
                                                  {"type": "json_schema", "json_schema": {"schema": schema}} if schema else {"type": "json_object"}),
                                                  [{"role": m["role"], "content": m.get("content") or ""} for m in messages])
            most = int(opt.get("num_predict") or -1)
            pieces, state = start(tok.encode(tok.format_chat(messages, req.tools)),
                                  SamplingParams(max_tokens=most if most > 0 else 100_000, temperature=float(opt.get("temperature", 0.8)), top_k=opt.get("top_k"),
                                                 top_p=opt.get("top_p"), seed=opt.get("seed"), constraint=constraint))
        except HTTPException as e:
            return refuse(e.status_code, e.detail)
        except (ValueError, KeyError) as e:
            return refuse(400, str(e))

        def line(message, **more):
            return {"model": model_name, "created_at": datetime.now(timezone.utc).isoformat(), "message": {"role": "assistant", **message}, "done": False, **more}

        def last(message):
            return line(message, done=True, done_reason=state["finish_reason"], total_duration=int((time.perf_counter() - began) * 1e9),
                        prompt_eval_count=state["prompt_tokens"], eval_count=state["completion_tokens"])

        def split(text):
            """The words he says, and the call he makes."""
            said, mark, call = text.partition("<tool_call>")
            if not (req.tools and mark):
                return {"content": text}
            try:
                call = json.loads(call[call.index("{"):call.rindex("}") + 1])
            except ValueError:                    # cut off by num_predict in the middle of the call
                return {"content": said.strip()}
            return {"content": said.strip(), "tool_calls": [{"function": {"name": call["name"], "arguments": call.get("arguments") or {}}}]}

        if not req.stream:
            return last(split("".join(pieces)))

        def lines():
            text = ""
            for piece in pieces:                  # with tools, wait: a piece may be the start of a call
                text += piece
                if not req.tools:
                    yield json.dumps(line({"content": piece})) + "\n"
            yield json.dumps(last(split(text) if req.tools else {"content": ""})) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    return app
