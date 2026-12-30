import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from handmade.layers import LayerNorm, MultiHeadAttention, gelu, rotary, scaled_dot_product_attention
from handmade.numpy_attention import attention_backward, attention_forward


def test_numpy_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    inputs = [rng.normal(size=(5, 4)) for _ in range(3)]
    mask, target = np.tril(np.ones((5, 5), bool)), rng.normal(size=(5, 4))

    def loss():
        return (attention_forward(*inputs, mask)[0] * target).sum()

    grads = attention_backward(target, attention_forward(*inputs, mask)[1])
    for x, grad in zip(inputs, grads):
        for i in np.ndindex(x.shape):
            keep, eps = x[i], 1e-6
            x[i] = keep + eps
            up = loss()
            x[i] = keep - eps
            down = loss()
            x[i] = keep
            assert abs((up - down) / (2 * eps) - grad[i]) < 1e-7


def test_attention_matches_pytorch():
    q, k, v = torch.randn(3, 2, 4, 6, 8).unbind(0)
    mask = torch.ones(6, 6, dtype=torch.bool).tril()
    ours, weights = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, mask), atol=1e-5)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 4, 6), atol=1e-5)


def test_multi_head_attention_matches_pytorch():
    ours, ref = MultiHeadAttention(32, 4), nn.MultiheadAttention(32, 4, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.q.weight, ours.k.weight, ours.v.weight]))
        ref.in_proj_bias.zero_()
        ref.out_proj.weight.copy_(ours.out.weight)
        ref.out_proj.bias.zero_()
    x = torch.randn(3, 7, 32)
    assert torch.allclose(ours(x), ref(x, x, x)[0], atol=1e-6)


def test_layer_norm_and_gelu_match_pytorch():
    x = torch.randn(4, 10, 16) * 5
    assert torch.allclose(LayerNorm(16)(x), F.layer_norm(x, (16,)), atol=1e-5)
    assert torch.allclose(gelu(x), F.gelu(x), atol=1e-5)


def test_rotary_depends_only_on_distance():
    a, b = torch.randn(2, 1, 1, 1, 16).double().unbind(0)

    def score(i, j):
        return (rotary(a, i) * rotary(b, j)).sum()

    assert torch.allclose(score(3, 7), score(103, 107))
    assert not torch.allclose(score(3, 7), score(3, 8))
