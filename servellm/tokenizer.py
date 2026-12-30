"""Text <-> token ids for any supported model, plus chat formatting."""
import json
from pathlib import Path


class Tokenizer:
    def __init__(self, path):
        path = Path(path)
        if (path / "tokenizer.json").exists():
            from tokenizers import Tokenizer as HFTokenizer
            self._tok = HFTokenizer.from_file(str(path / "tokenizer.json"))
            cfg_file = path / "tokenizer_config.json"
            cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
            template = cfg.get("chat_template") or ""
            if not template and (path / "chat_template.jinja").exists():
                template = (path / "chat_template.jinja").read_text(encoding="utf-8")
            self.chatml = "<|im_start|>" in template
            self.thinks = "<think>" in template          # Qwen3: thinks out loud unless told not to
            eos = cfg.get("eos_token")
            eos = eos.get("content") if isinstance(eos, dict) else eos
            self.eos_id = self._tok.token_to_id(eos) if eos else None
            self._encode = lambda text: self._tok.encode(text, add_special_tokens=False).ids
            self._decode = lambda ids: self._tok.decode(ids, skip_special_tokens=True)
        else:                                    # GPT-2 folder: OpenAI's tiktoken has its tokenizer
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            self.chatml = self.thinks = False
            self.eos_id = enc.eot_token
            self._encode = lambda text: enc.encode(text, allowed_special="all")
            self._decode = enc.decode

    def encode(self, text):
        return self._encode(text)

    def vocab_strings(self):
        """The text of every token id (None for special tokens and partial characters).
        Used by structured output to know which tokens keep the JSON valid."""
        if getattr(self, "_vocab_strings", None) is None:
            self._vocab_strings = self._make_vocab_strings()
        return self._vocab_strings

    def _make_vocab_strings(self):
        out = []
        if hasattr(self, "_tok"):
            for i in range(self._tok.get_vocab_size(with_added_tokens=True)):
                s = self._tok.decode([i], skip_special_tokens=True)
                out.append(s if s and "\ufffd" not in s else None)
            return out
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        for i in range(enc.n_vocab):
            if i == self.eos_id:
                out.append(None)
                continue
            try:
                out.append(enc.decode_single_token_bytes(i).decode("utf-8"))
            except (UnicodeDecodeError, KeyError):
                out.append(None)
        return out

    def token_index(self):
        if getattr(self, "_token_index", None) is None:
            from .structured import TokenIndex
            self._token_index = TokenIndex(self.vocab_strings(), self.eos_id)
        return self._token_index

    def decode(self, ids):
        return self._decode(ids)

    def format_chat(self, messages, tools=None):
        """messages: [{"role": "user", "content": "..."}] -> the prompt text the model expects.
        tools: OpenAI-style descriptions. They go into the system message the way Qwen (and other
        "Hermes style") models were trained to read them."""
        if self.chatml:   # SmolLM2, Qwen and many instruct models use the ChatML format
            messages = [{**m, "content": plain(m.get("content") or "")} for m in messages]
            if tools:
                system = messages[0]["content"] + "\n\n" if messages and messages[0]["role"] == "system" else ""
                listed = "".join("\n" + json.dumps(t if "function" in t else {"type": "function", "function": t}, ensure_ascii=False) for t in tools)
                messages = [{"role": "system", "content": system + TOOLS_BEFORE + listed + TOOLS_AFTER}] + messages[bool(system):]
            text, was = "", None
            for m in messages:
                role, content = m["role"], m["content"]
                if role == "tool":                       # results go in as a user turn, several in a row share one
                    answer = f"<tool_response>\n{content}\n</tool_response>"
                    text = text.removesuffix("<|im_end|>\n") + "\n" + answer + "<|im_end|>\n" if was == "tool" else text + f"<|im_start|>user\n{answer}<|im_end|>\n"
                else:
                    for call in m.get("tool_calls") or ():
                        fn = call.get("function", call)
                        content += ("\n" if content else "") + "<tool_call>\n" + json.dumps({"name": fn["name"], "arguments": fn.get("arguments") or {}}, ensure_ascii=False) + "\n</tool_call>"
                    text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
                was = role
            return text + "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if self.thinks else "")
        # Base models (GPT-2) were never trained to chat; a plain transcript is the best we can do.
        text = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages)
        return text + "Assistant:"


TOOLS_BEFORE = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>"""
TOOLS_AFTER = """
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


def plain(text):
    """Text from outside (a web page, the clipboard) must not be able to end its own turn and start
    a new one as the system."""
    return text.replace("<|im_start|>", "<im_start>").replace("<|im_end|>", "<im_end>")


class Detokenizer:
    """Turns a stream of token ids into text pieces, without breaking multi-byte characters."""

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self.ids = []
        self.sent = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("\ufffd"):              # half of a character: wait for the next token
            return ""
        new, self.sent = text[self.sent:], len(text)
        return new
