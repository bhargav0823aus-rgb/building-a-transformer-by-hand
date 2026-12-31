# Building a Transformer by Hand

A transformer built from basic tensor operations, to understand how each piece works. PyTorch provides tensors, automatic gradients and the optimiser. Everything else is written here: attention, layer norm, position encodings, the tokeniser, text sampling and the training loop. There is no `nn.Linear`, `nn.MultiheadAttention` or `nn.Transformer`.

## Why build one by hand?

The transformer was introduced in 2017 by a team at Google, for translation. The "T" in GPT stands for it. Today, the same design is behind chatbots, search engines, translation services and programs that generate pictures.

Anyone can load a finished transformer with three lines of code. But then the important questions stay open. Why does it need a mask? What exactly do the "heads" do? Why does it forget the order of words unless you do something about it? I built one from the bottom up, because every part that you write yourself has to be understood first.

There are two models here, made from the same blocks:

- **A GPT**, which continues a text. It only looks back. This is the design of today's chatbots.
- **An encoder-decoder**, which reads one sequence and writes another. This is the original design from 2017.

### The words used on this page

| Term | Meaning |
|---|---|
| Token | one piece of text, on average about three characters of code |
| Embedding | the list of 384 numbers that stands for a token |
| Attention | the step in which each token gathers information from others |
| Head | one of six attention steps that run side by side, each with its own view |
| Mask | a rule that says which tokens may be looked at |
| Shortcut (residual) | a path around a step, on which the old numbers are kept |
| Logits | the scores for each possible next token |

## How it works

<img src="images/how-it-works.png" alt="From text to the next piece, through six blocks" width="620">

The model reads the text so far and scores every possible next piece. One is chosen, added to the text, and the whole thing starts again. The **shortcuts** let information pass straight through, so each block only has to add something useful.

## One attention step, by hand

Every token sends out a **query** ("what am I looking for?"), a **key** ("what can I be found by?") and a **value** ("what do I have to say?"). Here are three tokens. To keep it short, each has only two numbers, and query, key and value are the same:

*the* = (1, 0) · *cat* = (0, 1) · *sat* = (1, 1)

What does *sat* learn from the others?

1. **Compare.** Multiply its query with each key, and add up: (1, 1)·(1, 0) = 1, (1, 1)·(0, 1) = 1, and (1, 1)·(1, 1) = 2.
2. **Scale.** Divide by the square root of the length, √2: 0.71, 0.71 and 1.41.
3. **Turn into shares.** With softmax, that gives 25%, 25% and 50%.
4. **Mix the values.** 0.25 × (1, 0) + 0.25 × (0, 1) + 0.50 × (1, 1) = **(0.75, 0.75)**.

Doing this for all three tokens gives a table of shares:

![Attention shares for three tokens, and how positions are marked](images/attention-by-hand.png)

The grey squares are the **mask**. *The* cannot see *cat*, because *cat* comes later. While learning, the model has the complete text in front of it. Without the mask, it could simply look at the next word that it is supposed to guess.

**Why divide by √2?** With longer lists of numbers, the sums get larger, and softmax would give nearly 100% to a single token. Then there would be hardly any gradient left to learn from. Dividing keeps the shares soft.

**Why six heads?** One token may need several things at once: the opening bracket it belongs to, the name of the function, the previous line. Each head has its own queries, keys and values, 64 numbers long, and looks for something different. Afterwards, their answers are joined.

**How does it know the order?** Attention by itself does not. *Dog bites man* and *man bites dog* would look the same. The right side of the picture shows the solution used here. Before comparing, each query and key is rotated like the hand of a clock, a bit further for every position. When two of them are compared, only the angle *between* them counts, so the model sees how far apart they are.

### Where the 11.4 million numbers are

| Part | Numbers | |
|---|---|---|
| Table of tokens | 786,432 | 2,048 tokens × 384 |
| Attention, 6 blocks | 3.5 million | four tables of 384 × 384 in each block |
| Feed-forward, 6 blocks | 7.1 million | 384 → 1,536 → 384 |
| Layer norm | 9,984 | a scale and a shift each time |

The last step, scoring all 2,048 tokens, needs no numbers of its own. It uses the table of tokens a second time.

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

### How to read these numbers

**Perplexity** says how unsure the model is. With 14.5, it is as unsure as if it had to choose between 14.5 equally likely tokens. The best counting model has to choose between 57. **Bits per byte** measures the same thing per character of the file, so that models with different tokens can be compared too.

The counting models show something interesting. Looking at two earlier tokens (3-gram) is better than looking at none or one. But looking at four (5-gram) is worse again, because most sequences of that length were never seen before. The transformer looks at up to 256 tokens and does not have this problem. It does not need the same sequence, only a similar one.

**The training in short:** 2,500 steps with 48 pieces of 256 tokens each. The training text has 2.3 million tokens, so each of them was seen about 13 times.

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

## The backward pass

A network learns by asking how each number should change. PyTorch can work this out by itself, and the larger models here use that. But in [numpy_attention.py](src/handmade/numpy_attention.py) I worked it out by hand once. It is only five lines:

```python
dv = a.T @ dy                                      # each value hears from everyone who listened to it
da = dy @ v.T                                      # how should the shares have been different?
ds = a * (da - (da * a).sum(axis=-1, keepdims=True))   # shares must add up to 100%, so more here means less there
dq = ds @ k / scale                                # pull the query towards the keys that should count more
dk = ds.T @ q / scale                              # and the keys towards the queries
```

A test changes every input by a tiny amount, looks at how the result moves, and compares that with these formulas.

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

## Questions you might ask

**What is missing compared with ChatGPT?** In principle very little, in practice almost everything: a far larger network, far more text, and a second training phase in which people teach it to be helpful. This model has 11.4 million numbers, and large ones have hundreds of billions.

**Why normalise before each step and not after?** The paper from 2017 did it afterwards. Doing it before turned out to be steadier in deep networks, and nearly all newer models do it that way.

**Why does the 10.7% for longer sequences matter?** Because it shows that a perfect score can be misleading. The model was right on every sequence of a length that it had practised. It had learned a table of positions and not the idea of "backwards". You only notice if you test something that was not in the training.

**What is the cache for?** When writing, only one token is new at each step. The keys and values of all earlier ones are the same as before, so they are stored. A test checks that the text comes out the same with and without it.

## Where to start reading

1. [numpy_attention.py](src/handmade/numpy_attention.py): attention in 40 lines, with the backward pass
2. [layers.py](src/handmade/layers.py): the building blocks
3. [model.py](src/handmade/model.py): the GPT and the encoder-decoder
4. [tokenizer.py](src/handmade/tokenizer.py): byte-pair encoding
5. [sample.py](src/handmade/sample.py): temperature, top-k, top-p and the cache

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 66 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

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
