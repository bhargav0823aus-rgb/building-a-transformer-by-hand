"""The building blocks. PyTorch supplies tensors and autograd; the layers are written here."""
import math

import torch
from torch import nn


class Linear(nn.Module):
    def __init__(self, n_in, n_out, bias=True, std=0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * std)
        self.bias = nn.Parameter(torch.zeros(n_out)) if bias else None

    def forward(self, x):
        y = x @ self.weight.T
        return y if self.bias is None else y + self.bias


class Embedding(nn.Module):
    def __init__(self, n, d, std=0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, d) * std)

    def forward(self, ids):
        return self.weight[ids]


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = ((x - mean) ** 2).mean(-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class Dropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        return x * (torch.rand_like(x) >= self.p) / (1 - self.p)


def gelu(x):
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


def sinusoidal_positions(n, d):
    pos = torch.arange(n)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2) / d)
    out = torch.zeros(n, d)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq)
    return out


def rotary(x, offset=0):
    """Rotary position embedding: rotate each pair of features by an angle set by position.

    Dot products between rotated vectors depend only on the distance between positions.
    x has shape (batch, heads, time, features).
    """
    t, d = x.shape[-2:]
    freq = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device) / d))
    angle = torch.arange(offset, offset + t, device=x.device)[:, None] * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def scaled_dot_product_attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.exp(scores - torch.logsumexp(scores, dim=-1, keepdim=True))
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Self-attention, or cross-attention when `context` is given.

    `mask` is True where attention is allowed, shaped to broadcast to (batch, heads, query, key).
    `cache` is a dict that keeps past keys and values, so generation only processes new tokens.
    """

    def __init__(self, d, heads, causal=False, use_rotary=False, dropout=0.0):
        super().__init__()
        assert d % heads == 0, "model width must divide evenly between heads"
        self.heads, self.causal, self.use_rotary = heads, causal, use_rotary
        self.q, self.k, self.v, self.out = (Linear(d, d) for _ in range(4))
        self.drop = Dropout(dropout)
        self.keep_weights, self.last_weights = False, None

    def _split(self, x):
        b, t, d = x.shape
        return x.view(b, t, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, context=None, mask=None, cache=None):
        source = x if context is None else context
        q, k, v = self._split(self.q(x)), self._split(self.k(source)), self._split(self.v(source))
        past = cache["k"].shape[-2] if cache else 0
        if self.use_rotary:
            q, k = rotary(q, past), rotary(k, past)
        if cache is not None:
            if cache:
                k, v = torch.cat((cache["k"], k), 2), torch.cat((cache["v"], v), 2)
            cache["k"], cache["v"] = k, v
        if self.causal:
            allowed = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool, device=x.device).tril(past)
            mask = allowed if mask is None else mask & allowed
        y, weights = scaled_dot_product_attention(q, k, v, mask)
        if self.keep_weights:
            self.last_weights = weights.detach()
        b, _, t, _ = y.shape
        return self.drop(self.out(y.transpose(1, 2).reshape(b, t, -1)))


class FeedForward(nn.Module):
    def __init__(self, d, dropout=0.0, expand=4):
        super().__init__()
        self.up, self.down, self.drop = Linear(d, expand * d), Linear(expand * d, d), Dropout(dropout)

    def forward(self, x):
        return self.drop(self.down(gelu(self.up(x))))


class Block(nn.Module):
    """Pre-norm block. Set `cross=True` for a decoder block that also reads an encoder."""

    def __init__(self, d, heads, causal=False, use_rotary=False, cross=False, dropout=0.0):
        super().__init__()
        self.norm1, self.norm2 = LayerNorm(d), LayerNorm(d)
        self.attn = MultiHeadAttention(d, heads, causal, use_rotary, dropout)
        self.ff = FeedForward(d, dropout)
        if cross:
            self.norm_cross, self.cross = LayerNorm(d), MultiHeadAttention(d, heads, dropout=dropout)

    def forward(self, x, mask=None, context=None, context_mask=None, cache=None):
        x = x + self.attn(self.norm1(x), mask=mask, cache=cache)
        if context is not None:
            x = x + self.cross(self.norm_cross(x), context=context, mask=context_mask)
        return x + self.ff(self.norm2(x))
