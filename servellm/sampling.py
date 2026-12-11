"""Turns the model's scores into an actual next token."""
import torch
import torch.nn.functional as F


def sample_next(logits, temperature=0.0, top_k=None, top_p=None, generator=None):
    """logits: [B, vocab] scores for the next token  ->  [B, 1] chosen token ids.

    temperature 0   -> greedy: always the highest score (repeatable).
    temperature > 0 -> random, weighted by probability. Lower = safer, higher = wilder.
    top_k           -> only the k highest-scoring tokens can be picked.
    top_p           -> only the smallest set of tokens whose probabilities add up to p.
    """
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits.float() / temperature

    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        before = probs.cumsum(dim=-1) - probs          # probability of everything ranked above
        sorted_logits = sorted_logits.masked_fill(before >= top_p, float("-inf"))  # top token always stays
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    if generator is not None and generator.device != probs.device:   # seeded CPU generator, GPU model
        return torch.multinomial(probs.cpu(), 1, generator=generator).to(logits.device)
    return torch.multinomial(probs, num_samples=1, generator=generator)
