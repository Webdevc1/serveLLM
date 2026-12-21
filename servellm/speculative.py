"""Week 10: speculative decoding.

A small "draft" model guesses k tokens ahead (cheap). The big "target" model checks all k
guesses in ONE forward pass (about as expensive as producing one token, because decode is
limited by reading the weights, not by maths). Every guess the target agrees with is a
token we got almost for free.

The output is EXACTLY what the target alone would produce:
  greedy:   accept a guess only if it equals the target's own top choice.
  sampling: accept with probability min(1, p_target / p_draft); on rejection, sample from
            the leftover distribution max(0, p_target - p_draft). (Leviathan et al., 2023)

Draft and target must share a tokenizer, e.g. SmolLM2-135M drafting for SmolLM2-360M.

With cuda_graph=True (Week 13, GPU only) both models decode by replaying CUDA graphs: one for
the draft's 1-token steps and one for the target's (k+1)-token verify step. Rolling back
rejected guesses costs nothing there: the position simply moves back.
"""
import torch
import torch.nn.functional as F

from .cache import KVCache


class _Cached:
    """A model plus its KV cache, behind one small interface: call with new tokens, read
    .length, truncate(n). Normal growing cache, or (cuda_graph) a static one with graphs."""

    def __init__(self, model, cuda_graph=False, max_len=None, step_sizes=(1,), role="main"):
        self.model, self.length = model, 0
        if cuda_graph:
            from .cuda_graph import get_decoder
            self.dec, self.cache = get_decoder(model, 1, max_len, step_sizes, role), None
        else:
            self.dec, self.cache = None, KVCache(model.n_layer)

    def __call__(self, x):
        if self.dec is None:
            out = self.model(x, self.cache)
        elif self.length == 0:
            out = self.dec.prefill(x)
        else:
            out = self.dec.run(x, self.length)
        self.length += x.shape[1]
        return out

    def truncate(self, n):
        if self.cache is not None:
            self.cache.truncate(n)
        self.length = n


def _draw(dist, generator):
    if generator is not None and generator.device != dist.device:
        dist = dist.cpu()
    return torch.multinomial(dist, 1, generator=generator).item()


@torch.no_grad()
def speculative_generate(target, draft, ids, max_new_tokens, k=4, temperature=0.0,
                         generator=None, eos_id=None, cuda_graph=False):
    """Returns (new token ids, stats).  ids: [1, T] prompt."""
    dev = next(target.parameters()).device
    ids = ids.to(dev)
    limit = min(target.max_len, draft.max_len)
    if cuda_graph:
        from .cuda_graph import bucket_len
        room = bucket_len(ids.shape[1] + max_new_tokens + k + 1, limit)
        tc = _Cached(target, True, room, step_sizes=(k + 1,), role="target")
        dc = _Cached(draft, True, room, step_sizes=(1,), role="draft")
    else:
        tc, dc = _Cached(target), _Cached(draft)
    if ids.shape[1] > 1:                       # both caches hold every token except the last one
        tc(ids[:, :-1])
        dc(ids[:, :-1])
    last = ids[:, -1:]
    probs = lambda logits: F.softmax(logits.float() / temperature, dim=-1)
    out, proposed, accepted, target_calls = [], 0, 0, 0
    if cuda_graph:
        limit = min(limit, room)

    while len(out) < max_new_tokens:
        L0 = tc.length
        if L0 + 1 > limit:
            break
        kk = max(0, min(k, max_new_tokens - len(out) - 1, limit - L0 - 1))

        # 1. The draft proposes kk tokens, one at a time.
        x, drafts, q_dists = last, [], []
        for _ in range(kk):
            lg = dc(x)[0, -1]
            if temperature == 0:
                d = lg.argmax().item()
            else:
                q = probs(lg)
                q_dists.append(q)
                d = _draw(q, generator)
            drafts.append(d)
            x = torch.tensor([[d]], device=dev)

        # 2. The target scores [last, d1, ..., dkk] in ONE forward pass.
        cand = torch.cat([last, torch.tensor([drafts], device=dev, dtype=last.dtype)], dim=1) if drafts else last
        t_logits = tc(cand)[0]                               # [kk + 1, vocab]
        target_calls += 1

        # 3. Keep the longest run of guesses the target agrees with.
        n = 0
        for i, d in enumerate(drafts):
            if temperature == 0:
                ok = t_logits[i].argmax().item() == d
            else:
                p, q = probs(t_logits[i]), q_dists[i]
                u = torch.rand(1, generator=generator).item()
                ok = u < min(1.0, (p[d] / q[d].clamp(min=1e-20)).item())
            if not ok:
                break
            n += 1

        if n < kk:                                           # rejected: the target picks instead
            if temperature == 0:
                fix = t_logits[n].argmax().item()
            else:
                resid = (probs(t_logits[n]) - q_dists[n]).clamp(min=0)
                fix = _draw(resid / resid.sum() if resid.sum() > 0 else probs(t_logits[n]), generator)
        else:                                                # all accepted: one bonus token for free
            fix = t_logits[kk].argmax().item() if temperature == 0 else _draw(probs(t_logits[kk]), generator)
        new = drafts[:n] + [fix]
        proposed, accepted = proposed + kk, accepted + n

        # 4. Roll both caches back so they hold exactly the accepted tokens.
        tc.truncate(L0 + 1 + n)
        if n < kk:
            dc.truncate(L0 + 1 + n)
        elif kk > 0:
            dc(torch.tensor([[drafts[-1]]], device=dev))          # the draft never saw its last guess
        else:
            dc(last)

        if eos_id is not None and eos_id in new:
            out += new[:new.index(eos_id)]
            break
        out += new
        last = torch.tensor([[fix]], device=dev)

    stats = {"proposed": proposed, "accepted": accepted, "target_calls": target_calls,
             "acceptance_rate": accepted / proposed if proposed else 0.0,
             "tokens_per_target_call": len(out) / target_calls if target_calls else 0.0}
    return out[:max_new_tokens], stats
