import json
from dataclasses import dataclass, fields


@dataclass
class GPT2Config:
    vocab_size: int = 50257   # number of tokens the model knows
    n_positions: int = 1024   # longest text it can read at once
    n_embd: int = 768         # numbers used to represent each token
    n_layer: int = 12         # transformer blocks stacked on top of each other
    n_head: int = 12          # attention heads per block
    layer_norm_epsilon: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head  # 768 / 12 = 64

    @classmethod
    def from_json(cls, path) -> "GPT2Config":
        with open(path) as f:
            raw = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})
