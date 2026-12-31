# Building a Transformer by Hand

A transformer built from basic tensor operations, to understand how each piece works. PyTorch provides tensors, automatic gradients and the optimiser. Everything else is written here: attention, layer norm, position encodings, the tokeniser, text sampling and the training loop. There is no `nn.Linear`, `nn.MultiheadAttention` or `nn.Transformer`.

## How it works

<img src="images/how-it-works.png" alt="From text to the next piece, through six blocks" width="620">

The model reads the text so far and scores every possible next piece. One is chosen, added to the text, and the whole thing starts again. The **shortcuts** let information pass straight through, so each block only has to add something useful.

## Results

### A small language model that writes Python

An 11.4 million parameter GPT, trained for 13 minutes on a laptop GPU (RTX 4070). The training text is the source code of Python's own standard library, so nothing needs downloading. Whole files were held out for testing.

| Model | Perplexity (lower is better) | Bits per byte |
|---|---|---|
| 1-gram | 593.0 | 3.10 |
| 2-gram | 84.7 | 2.15 |
| 3-gram | 57.3 | 1.96 |
| 5-gram | 66.0 | 2.03 |
| **Transformer** | **14.5** | **1.30** |

![Loss during training](results/loss.png)

The gap between the two lines shows overfitting: 2.3 million tokens is a small training set for this model. The version with the best validation loss is the one tested.

Given `def read_config(path):`, it continues:

```python
def read_config(path):
    """Reads the forked directory and return a link."""
    # Make sure the first directory has been created by the system path.
    if os.path.isdir(path):
        path = os.fspath(path)
        if os.path.isdir(path):
            path = os.path.join(path, path)
```

The syntax, indentation and docstring style are right. The code makes no sense, which is about what a model this size can do.

### Reversing a sequence

The original encoder-decoder design, trained to reverse a list of digits and tested on 2,000 sequences it had never seen. The whole output must be correct to count.

| Length | Exactly right |
|---|---|
| 8 to 12 digits (lengths used in training) | 100% |
| 13 to 16 digits (longer than in training) | 10.7% |

It learned the task but not the general rule. Sinusoidal positions give it nothing to go on for places it was never trained on.

### Where it looks

![Attention maps](results/attention.png)

Each row is a token, and darker squares are the earlier tokens it draws on. The empty upper triangle is the causal mask: no token can see the future.

## How it is checked

| Check | Test |
|---|---|
| Hand-derived attention gradients in NumPy | match numerical gradients |
| Attention, multi-head attention, layer norm, GELU, loss | match PyTorch's own versions |
| Causal mask | changing later tokens never changes earlier outputs |
| Key-value cache | gives the same logits and text as recomputing everything |
| Rotary positions | attention scores depend only on distance |
| Padding | does not change the answer |
| Learning | can memorise one batch |
| Tokeniser | any text, including emoji, survives a round trip |

## Where to start reading

1. [numpy_attention.py](src/handmade/numpy_attention.py): attention in 40 lines, with the backward pass
2. [layers.py](src/handmade/layers.py): the building blocks
3. [model.py](src/handmade/model.py): the GPT and the encoder-decoder
4. [tokenizer.py](src/handmade/tokenizer.py): byte-pair encoding
5. [sample.py](src/handmade/sample.py): temperature, top-k, top-p and the cache

## Code map

![Every file and function](docs/code-map.png)

Each box is a file. Orange boxes are the ones you run, and arrows show which file uses which. **[Read the full guide](docs/CODE_MAP.md)** for what each of the 66 functions, classes and methods does, why it is there, and what uses it.

## Run it

```bash
pip install -e .[dev]
python -m pytest                    # 15 tests
python -m handmade.train_reverse    # under a minute on a GPU
python -m handmade.train            # about 15 minutes on a GPU
python -m handmade.plots
```

Your numbers will differ slightly, because the training text depends on your Python version. These used Python 3.14.3 and one random seed.

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (2016)
