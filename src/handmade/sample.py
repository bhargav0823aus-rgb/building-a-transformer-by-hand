"""Turning next-token scores into text."""
import torch


def filter_logits(logits, top_k=None, top_p=None):
    """Remove unlikely tokens. top_k keeps the k best; top_p keeps the smallest set reaching p."""
    logits = logits.clone()
    if top_k is not None:
        kth = logits.topk(min(top_k, logits.shape[-1])).values[..., -1:]
        logits[logits < kth] = float("-inf")
    if top_p is not None:
        ordered, index = logits.sort(descending=True)
        probs = ordered.softmax(-1)
        drop = probs.cumsum(-1) - probs >= top_p  # the token that crosses p is kept
        logits[drop.scatter(-1, index, drop)] = float("-inf")
    return logits


@torch.no_grad()
def generate(model, ids, n_new, temperature=1.0, top_k=None, top_p=None, use_cache=True, seed=None):
    """temperature=0 means greedy. Total length must fit in the model's context."""
    model.eval()
    assert ids.shape[1] + n_new <= model.context, "prompt plus new tokens exceeds the context"
    rng = torch.Generator(device=ids.device)
    if seed is not None:
        rng.manual_seed(seed)
    caches = model.new_cache() if use_cache else None
    step = ids
    for _ in range(n_new):
        logits = model(step, caches)[:, -1].float()
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = filter_logits(logits / temperature, top_k, top_p).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=rng)
        ids = torch.cat((ids, nxt), 1)
        step = nxt if use_cache else ids
    return ids
