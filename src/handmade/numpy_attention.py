"""Single-head attention in NumPy, with the backward pass worked out by hand.

Forward:   S = Q K^T / sqrt(d),   A = softmax(S),   Y = A V

Backward, where dX means dLoss/dX:
    dV = A^T dY
    dA = dY V^T
    dS = A * (dA - sum(dA * A, axis=-1))      (softmax Jacobian, row by row)
    dQ = dS K / sqrt(d)
    dK = dS^T Q / sqrt(d)
"""
import numpy as np


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)  # avoids overflow, does not change the result
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attention_forward(q, k, v, mask=None):
    """mask is True where attention is allowed. Returns the output and a cache for backward."""
    scores = q @ k.T / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -1e30)
    weights = softmax(scores)
    return weights @ v, (q, k, v, weights, mask)


def attention_backward(dy, cache):
    """Gradients of the loss with respect to q, k and v."""
    q, k, v, a, mask = cache
    dv = a.T @ dy
    da = dy @ v.T
    ds = a * (da - (da * a).sum(axis=-1, keepdims=True))
    if mask is not None:
        ds = np.where(mask, ds, 0.0)
    scale = np.sqrt(q.shape[-1])
    return ds @ k / scale, ds.T @ q / scale, dv
