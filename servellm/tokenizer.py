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
            self.chatml = "<|im_start|>" in (cfg.get("chat_template") or "")
            eos = cfg.get("eos_token")
            eos = eos.get("content") if isinstance(eos, dict) else eos
            self.eos_id = self._tok.token_to_id(eos) if eos else None
            self._encode = lambda text: self._tok.encode(text, add_special_tokens=False).ids
            self._decode = lambda ids: self._tok.decode(ids, skip_special_tokens=True)
        else:                                    # GPT-2 folder: OpenAI's tiktoken has its tokenizer
            import tiktoken
            enc = tiktoken.get_encoding("gpt2")
            self.chatml = False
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

    def format_chat(self, messages):
        """messages: [{"role": "user", "content": "..."}] -> the prompt text the model expects."""
        if self.chatml:   # SmolLM2 and many instruct models use the ChatML format
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            return text + "<|im_start|>assistant\n"
        # Base models (GPT-2) were never trained to chat; a plain transcript is the best we can do.
        text = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages)
        return text + "Assistant:"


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
