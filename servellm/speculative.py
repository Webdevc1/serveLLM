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
"""
import torch
import torch.nn.functional as F

from .cache import KVCache


def _draw(dist, generator):
    if generator is not None and generator.device != dist.device:
        dist = dist.cpu()
    return torch.multinomial(dist, 1, generator=generator).item()


@torch.no_grad()
def speculative_generate(target, draft, ids, max_new_tokens, k=4, temperature=0.0,
                         generator=None, eos_id=None):
    """Returns (new token ids, stats).  ids: [1, T] prompt."""
    dev = next(target.parameters()).device
    ids = ids.to(dev)
    tc, dc = KVCache(target.n_layer), KVCache(draft.n_layer)
    if ids.shape[1] > 1:                       # both caches hold every token except the last one
        target(ids[:, :-1], tc)
        draft(ids[:, :-1], dc)
    last = ids[:, -1:]
    probs = lambda logits: F.softmax(logits.float() / temperature, dim=-1)
    out, proposed, accepted, target_calls = [], 0, 0, 0
    limit = min(target.max_len, draft.max_len)

    while len(out) < max_new_tokens:
        L0 = tc.length
        if L0 + 1 > limit:
            break
        kk = max(0, min(k, max_new_tokens - len(out) - 1, limit - L0 - 1))

        # 1. The draft proposes kk tokens, one at a time.
        x, drafts, q_dists = last, [], []
        for _ in range(kk):
            lg = draft(x, dc)[0, -1]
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
        t_logits = target(cand, tc)[0]                       # [kk + 1, vocab]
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
            draft(torch.tensor([[drafts[-1]]], device=dev), dc)  # the draft never saw its last guess
        else:
            draft(last, dc)

        if eos_id is not None and eos_id in new:
            out += new[:new.index(eos_id)]
            break
        out += new
        last = torch.tensor([[fix]], device=dev)

    stats = {"proposed": proposed, "accepted": accepted, "target_calls": target_calls,
             "acceptance_rate": accepted / proposed if proposed else 0.0,
             "tokens_per_target_call": len(out) / target_calls if target_calls else 0.0}
    return out[:max_new_tokens], stats
