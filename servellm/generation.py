"""The generation loop: prefill once, then decode one token at a time."""
import torch

from .cache import KVCache
from .sampling import sample_next


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def stream(model, ids, max_new_tokens, temperature=0.0, top_k=None, top_p=None,
           use_cache=True, generator=None, eos_id=None, constraint=None, cuda_graph=False):
    """Yields new token ids one at a time ([B, 1] each). Stops early at eos_id.

    constraint: a structured.JsonConstraint (batch size 1). Tokens that would break the JSON
    are masked out before sampling, and generation stops as soon as the JSON is complete.
    cuda_graph: replay each decode step as a recorded CUDA graph (Week 13; GPU only). Same
    tokens, far fewer kernel launches.
    """
    max_len = model.max_len
    ids = ids[:, -max_len:].to(_device(model))
    if constraint is not None and ids.size(0) != 1:
        raise ValueError("structured output works with one prompt at a time here; use the engine for batches")

    def pick(logits):
        if constraint is not None:
            logits = constraint.apply(logits)
        return sample_next(logits, temperature, top_k, top_p, generator)

    def is_end(t):
        if constraint is not None and int(t) == constraint.index.eos_id:
            return True
        return eos_id is not None and bool((t == eos_id).all())

    def accept(t):                                   # True = the JSON is finished after this token
        if constraint is None:
            return False
        constraint.advance(int(t))
        return constraint.done

    if use_cache and cuda_graph:
        from .cuda_graph import bucket_len, get_decoder
        B, P = ids.shape
        dec = get_decoder(model, B, bucket_len(P + max_new_tokens, max_len))
        logits = dec.prefill(ids)                    # PREFILL as usual, copied into the static cache
        n = P                                        # tokens in the cache so far
        for _ in range(max_new_tokens):
            next_id = pick(logits[:, -1, :])
            if is_end(next_id):
                return
            finished = accept(next_id)
            yield next_id
            if finished or n >= dec.max_len:
                return
            logits = dec.run(next_id, n)             # DECODE: one graph replay = the whole step
            n += 1
    elif use_cache:
        cache = KVCache(model.n_layer)
        logits = model(ids, cache)                   # PREFILL: the whole prompt in one pass
        for _ in range(max_new_tokens):
            next_id = pick(logits[:, -1, :])
            if is_end(next_id):
                return
            finished = accept(next_id)
            yield next_id
            if finished or cache.length >= max_len:
                return
            logits = model(next_id, cache)           # DECODE: only the one new token
    else:
        for _ in range(max_new_tokens):              # the slow Week 1 way, kept for comparison
            logits = model(ids[:, -max_len:])
            next_id = pick(logits[:, -1, :])
            if is_end(next_id):
                return
            finished = accept(next_id)
            yield next_id
            if finished:
                return
            ids = torch.cat([ids, next_id], dim=1)


def generate(model, ids, max_new_tokens, **kwargs):
    """Returns the prompt plus all new tokens: [B, T + new]."""
    new = [t.to(ids.device) for t in stream(model, ids, max_new_tokens, **kwargs)]
    return torch.cat([ids] + new, dim=1)


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, temperature=0.0, top_k=None, top_p=None,
                   generator=None, eos_id=None, pad_id=0):
    """Runs several prompts of different lengths TOGETHER (static batching).

    prompts: list of token-id lists.  Returns a list of new-token lists, one per prompt.
    Why it's faster: every decode step reads all the weights once and produces a token
    for EVERY prompt, instead of reading the weights once per prompt.
    """
    dev = _device(model)
    B, L = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
    valid = torch.zeros(B, L, dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):            # LEFT padding: all prompts end in the last column
        ids[i, L - len(p):] = torch.tensor(p, device=dev)
        valid[i, L - len(p):] = True

    cache = KVCache(model.n_layer)
    logits = model(ids, cache, valid)          # prefill all prompts at once
    out = [[] for _ in range(B)]
    finished = [False] * B
    for _ in range(max_new_tokens):
        next_id = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)  # [B, 1]
        for i, t in enumerate(next_id[:, 0].tolist()):
            if finished[i]:
                continue
            if eos_id is not None and t == eos_id:
                finished[i] = True
            else:
                out[i].append(t)
        if all(finished) or cache.length >= model.max_len:
            break
        logits = model(next_id, cache)         # finished prompts keep riding along (Week 5 fixes this)
    return out
