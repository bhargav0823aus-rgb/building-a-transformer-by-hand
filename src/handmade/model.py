"""Two complete models: a GPT-style decoder and the original encoder-decoder."""
import torch
from torch import nn

from .layers import Block, Dropout, Embedding, LayerNorm, Linear, sinusoidal_positions


def cross_entropy(logits, targets, ignore=-100):
    keep = targets != ignore
    logits, targets = logits[keep].float(), targets[keep]
    log_probs = logits - torch.logsumexp(logits, -1, keepdim=True)
    return -log_probs[torch.arange(len(targets), device=targets.device), targets].mean()


class GPT(nn.Module):
    def __init__(self, vocab, d=384, layers=6, heads=6, context=256, dropout=0.1):
        super().__init__()
        self.config = dict(vocab=vocab, d=d, layers=layers, heads=heads, context=context, dropout=dropout)
        self.context = context
        self.embed, self.drop = Embedding(vocab, d), Dropout(dropout)
        self.blocks = nn.ModuleList(
            Block(d, heads, causal=True, use_rotary=True, dropout=dropout) for _ in range(layers))
        self.norm = LayerNorm(d)
        for block in self.blocks:  # keep the residual stream at a steady scale as depth grows
            for layer in (block.attn.out, block.ff.down):
                layer.weight.data /= (2 * layers) ** 0.5

    def forward(self, ids, caches=None):
        x = self.drop(self.embed(ids))
        for i, block in enumerate(self.blocks):
            x = block(x, cache=None if caches is None else caches[i])
        return self.norm(x) @ self.embed.weight.T  # output layer shares the embedding weights

    def new_cache(self):
        return [{} for _ in self.blocks]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class Seq2Seq(nn.Module):
    def __init__(self, vocab, d=128, layers=2, heads=4, max_len=64, pad=0, dropout=0.0):
        super().__init__()
        self.pad = pad
        self.embed = Embedding(vocab, d, std=d ** -0.5)
        self.register_buffer("positions", sinusoidal_positions(max_len, d), persistent=False)
        self.scale = d ** 0.5
        self.encoder = nn.ModuleList(Block(d, heads, dropout=dropout) for _ in range(layers))
        self.decoder = nn.ModuleList(
            Block(d, heads, causal=True, cross=True, dropout=dropout) for _ in range(layers))
        self.enc_norm, self.dec_norm, self.head = LayerNorm(d), LayerNorm(d), Linear(d, vocab)

    def _embed(self, ids):
        return self.embed(ids) * self.scale + self.positions[: ids.shape[1]]

    def encode(self, src):
        mask = (src != self.pad)[:, None, None, :]
        x = self._embed(src)
        for block in self.encoder:
            x = block(x, mask=mask)
        return self.enc_norm(x), mask

    def decode(self, tgt, memory, memory_mask):
        x = self._embed(tgt)
        for block in self.decoder:
            x = block(x, context=memory, context_mask=memory_mask)
        return self.head(self.dec_norm(x))

    def forward(self, src, tgt):
        return self.decode(tgt, *self.encode(src))
