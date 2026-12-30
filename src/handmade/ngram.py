"""An n-gram language model, the baseline the transformer has to beat.

Uses Witten-Bell smoothing: each order is blended with the shorter one, trusting the longer
context more when it has been seen often with few different continuations.
"""
import math
from collections import Counter, defaultdict


class NGram:
    def __init__(self, order, vocab):
        self.order, self.vocab = order, vocab
        self.counts = [defaultdict(Counter) for _ in range(order)]

    def fit(self, ids):
        for n in range(self.order):
            table = self.counts[n]
            for i in range(n, len(ids)):
                table[tuple(ids[i - n:i])][ids[i]] += 1
        self.totals = [{c: sum(t.values()) for c, t in table.items()} for table in self.counts]
        return self

    def prob(self, context, token):
        p = 1 / self.vocab
        for n in range(self.order):
            key = tuple(context[len(context) - n:])
            seen = self.counts[n].get(key)
            if len(key) < n or not seen:
                break
            total, kinds = self.totals[n][key], len(seen)
            p = (seen.get(token, 0) + kinds * p) / (total + kinds)
        return p

    def loss(self, ids):
        """Average negative log-likelihood in nats per token."""
        k = self.order - 1
        return -sum(math.log(self.prob(ids[max(0, i - k):i], ids[i])) for i in range(1, len(ids))) / (len(ids) - 1)
