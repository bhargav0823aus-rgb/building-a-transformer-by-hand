# Building a Transformer by Hand

A Transformer built in Python from basic tensor operations, without `nn.Transformer` or `nn.MultiheadAttention`.

> **Status: planned.** This repo holds the design and roadmap. No code or results yet.

## Goal

Build each part of the architecture in *Attention Is All You Need* (Vaswani et al., 2017) by hand, test it against a trusted reference, then train a small GPT-style language model with it.

## Roadmap

- [ ] Scaled dot-product attention in NumPy, with a hand-derived backward pass
- [ ] Multi-head attention with causal and padding masks (PyTorch tensors)
- [ ] Positional encodings: sinusoidal, then rotary (RoPE)
- [ ] Layer norm, feed-forward block, residual connections
- [ ] Encoder-decoder model on a toy sequence task (copy / reverse)
- [ ] Decoder-only model trained on a small public-domain text corpus
- [ ] Byte-pair encoding tokeniser
- [ ] Sampling: greedy, temperature, top-k, top-p, and a KV cache
- [ ] Attention-map visualisation

## How it will be checked

| Check | Method |
|---|---|
| Correct forward pass | Same weights, same input: output matches the PyTorch reference within tolerance |
| Correct gradients | Numerical gradient check on the NumPy version |
| No information leak | Changing a future token must not change earlier outputs |
| Can learn | Overfits a single batch, then beats an n-gram baseline on held-out text |

## Planned layout

```
src/transformer/   attention, layers, model, tokeniser, sampling
tests/             reference, gradient and mask tests
notebooks/         step-by-step walkthrough
```
