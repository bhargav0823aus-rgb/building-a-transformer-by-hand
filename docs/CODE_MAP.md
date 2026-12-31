# Code map: Building a Transformer by Hand

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [numpy_attention.py](../src/handmade/numpy_attention.py) | Attention in its simplest form, with the backward pass worked out by hand. | nothing else here |
| [layers.py](../src/handmade/layers.py) | The building blocks of a transformer. | nothing else here |
| [model.py](../src/handmade/model.py) | Two complete models. | [layers.py](#layerspy) |
| [tokenizer.py](../src/handmade/tokenizer.py) | Splits text into pieces with byte-pair encoding. | nothing else here |
| [data.py](../src/handmade/data.py) | Finds the training text on your own computer. | nothing else here |
| [ngram.py](../src/handmade/ngram.py) | The baseline that the transformer has to beat. | nothing else here |
| [sample.py](../src/handmade/sample.py) | Turns scores into text. | nothing else here |
| [train.py](../src/handmade/train.py) | Trains the language model and compares it with the baseline. | [data.py](#datapy), [model.py](#modelpy), [ngram.py](#ngrampy), [sample.py](#samplepy), [tokenizer.py](#tokenizerpy) |
| [train_reverse.py](../src/handmade/train_reverse.py) | Trains the encoder-decoder to reverse digits. | [model.py](#modelpy) |
| [plots.py](../src/handmade/plots.py) | Draws the loss curve and the attention maps. | [model.py](#modelpy), [tokenizer.py](#tokenizerpy) |

## numpy_attention.py

Attention in its simplest form, with the backward pass worked out by hand.

This file does not use PyTorch at all. It is the best place to start, because the whole idea of attention fits on one page: compare, turn into shares, mix. The backward pass is explained in the comment at the top.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`softmax()`](../src/handmade/numpy_attention.py#L15) | Turns scores into shares that add up to 1<br>*Takes* `x` | Attention shares its focus between words | `attention_forward` |
| [`attention_forward()`](../src/handmade/numpy_attention.py#L21) | Scores every word against every other and mixes them by share<br>*Takes* `q`, `k`, `v`, `mask=None` | This is attention itself, in five lines | the tests, or you |
| [`attention_backward()`](../src/handmade/numpy_attention.py#L30) | Works out how each input should change to reduce the loss<br>*Takes* `dy`, `cache` | Shows what PyTorch normally does for you | the tests, or you |

## layers.py

The building blocks of a transformer.

Everything in the larger models is made from these parts. `Linear`, `Embedding` and `LayerNorm` are small and could be replaced by PyTorch's own. The interesting one is `MultiHeadAttention`, which can work in three ways: looking at its own text, looking only backwards, or looking at another text.

`Block` puts the parts together, always in the same order: normalise, calculate, add to the old numbers.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Linear`](../src/handmade/layers.py#L8) | Multiplies by a table and adds a shift | The basic layer of every network | `FeedForward.__init__`, `MultiHeadAttention.__init__`, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L9) | Fills the table with small random numbers<br>*Takes* `n_in`, `n_out`, `bias=True`, `std=0.02` | Learning needs a starting point | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L14) | Multiplies the input by the table and adds the shift<br>*Takes* `x` | Attention, the feed-forward part and the output layer all rely on this step | runs when you call the object, as in `x(...)` |
| [`class Embedding`](../src/handmade/layers.py#L19) | A table with one row of numbers per token | Turns token numbers into something a network can work with | `GPT.__init__` in model.py, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L20) | Fills the table with small random numbers<br>*Takes* `n`, `d`, `std=0.02` | The rows become meaningful through training | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L24) | Looks up the rows for some tokens<br>*Takes* `ids` | The first step of every model | runs when you call the object, as in `x(...)` |
| [`class LayerNorm`](../src/handmade/layers.py#L28) | Gives each token's numbers an average of 0 and a spread of 1 | Keeps the numbers steady in a deep network | `Block.__init__`, `GPT.__init__` in model.py, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L29) | Creates a learnable scale and shift<br>*Takes* `d`, `eps=1e-05` | The model can undo the effect where that helps | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L35) | Centres each token's numbers, evens out their spread, then rescales them<br>*Takes* `x` | Runs before attention and before the feed-forward part, so neither sees extreme numbers | runs when you call the object, as in `x(...)` |
| [`class Dropout`](../src/handmade/layers.py#L41) | Switches off random numbers while learning | Stops the model from relying on any single one | `FeedForward.__init__`, `GPT.__init__` in model.py, `MultiHeadAttention.__init__` |
| [`.__init__()`](../src/handmade/layers.py#L42) | Sets the share to switch off<br>*Takes* `p` | 0 turns it off completely | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L46) | Applies it, but only while learning<br>*Takes* `x` | Predictions should not be random | runs when you call the object, as in `x(...)` |
| [`gelu()`](../src/handmade/layers.py#L52) | A smooth bend: keeps large values and softens negative ones<br>*Takes* `x` | Without bends, many layers would act like one | `FeedForward.forward` |
| [`sinusoidal_positions()`](../src/handmade/layers.py#L56) | Makes a fixed pattern of waves for each position<br>*Takes* `n`, `d` | Tells the encoder-decoder where each token is | `Seq2Seq.__init__` in model.py |
| [`rotary()`](../src/handmade/layers.py#L65) | Rotates the numbers by an angle that depends on the position<br>*Takes* `x`, `offset=0` | Attention then depends on the distance between tokens | `MultiHeadAttention.forward` |
| [`scaled_dot_product_attention()`](../src/handmade/layers.py#L79) | Scores, applies the mask, and mixes the values<br>*Takes* `q`, `k`, `v`, `mask=None` | The core formula of the paper | `MultiHeadAttention.forward` |
| [`class MultiHeadAttention`](../src/handmade/layers.py#L87) | Runs several small attentions side by side | Each head can look for something different | `Block.__init__` |
| [`.__init__()`](../src/handmade/layers.py#L94) | Creates the four tables: query, key, value and output<br>*Takes* `d`, `heads`, `causal=False`, `use_rotary=False`, `dropout=0.0` | Also sets whether it may look ahead | runs when you create one |
| [`._split()`](../src/handmade/layers.py#L102) | Cuts the numbers into one part per head<br>*Takes* `x` | Lets all heads run at the same time | `.forward()` |
| [`.forward()`](../src/handmade/layers.py#L106) | Runs attention, with an optional mask, second text and cache<br>*Takes* `x`, `context=None`, `mask=None`, `cache=None` | One class covers every use in both models | runs when you call the object, as in `x(...)` |
| [`class FeedForward`](../src/handmade/layers.py#L126) | Two layers with a bend in between | Each token thinks about what it has gathered | `Block.__init__` |
| [`.__init__()`](../src/handmade/layers.py#L127) | Creates two layers: one that widens the numbers and one that narrows them again<br>*Takes* `d`, `dropout=0.0`, `expand=4` | The inner one is four times wider, which gives the model room to work | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L131) | Widens each token's numbers, bends them, and narrows them again<br>*Takes* `x` | Each token works alone here. Attention is where tokens exchange information | runs when you call the object, as in `x(...)` |
| [`class Block`](../src/handmade/layers.py#L135) | Attention, then feed-forward, each with a shortcut around it | The unit that is stacked to build a model | `GPT.__init__` in model.py, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L138) | Creates the attention, the feed-forward part and the normalisation before each<br>*Takes* `d`, `heads`, `causal=False`, `use_rotary=False`, `cross=False`, `dropout=0.0` | A decoder block also gets a second attention, for reading the encoder | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L146) | Runs the parts and adds the shortcuts<br>*Takes* `x`, `mask=None`, `context=None`, `context_mask=None`, `cache=None` | The shortcuts let the signal pass through many layers | runs when you call the object, as in `x(...)` |

## model.py

Two complete models.

`GPT` is a stack of blocks that only look backwards. `Seq2Seq` has two stacks: one reads the input in both directions, and the other writes the output and looks at the first one while doing so.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`cross_entropy()`](../src/handmade/model.py#L8) | Measures how surprised the model is by the right answer<br>*Takes* `logits`, `targets`, `ignore=-100` | The loss for both models | `evaluate` in train.py, `main` in train.py, `main` in train_reverse.py |
| [`class GPT`](../src/handmade/model.py#L15) | A decoder-only model that writes text | The design behind today's chat models | `main` in plots.py, `main` in train.py |
| [`.__init__()`](../src/handmade/model.py#L16) | Creates the embedding table, a stack of blocks and the output layer<br>*Takes* `vocab`, `d=384`, `layers=6`, `heads=6`, `context=256`, `dropout=0.1` | The output layer reuses the embedding table, which saves numbers and often helps | runs when you create one |
| [`.forward()`](../src/handmade/model.py#L28) | Gives a score to every possible next token<br>*Takes* `ids`, `caches=None` | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`.new_cache()`](../src/handmade/model.py#L34) | Makes an empty cache for each block | Lets writing skip work that is already done | `generate` in sample.py |
| [`.n_params()`](../src/handmade/model.py#L37) | Counts the numbers the model learns | Reported in the README | `main` in train.py |
| [`class Seq2Seq`](../src/handmade/model.py#L41) | An encoder-decoder, as in the original paper | Reads one sequence and writes another | `main` in train_reverse.py |
| [`.__init__()`](../src/handmade/model.py#L42) | Creates the encoder, the decoder and the position table<br>*Takes* `vocab`, `d=128`, `layers=2`, `heads=4`, `max_len=64`, `pad=0`, `dropout=0.0` | Both sides share one embedding table | runs when you create one |
| [`._embed()`](../src/handmade/model.py#L53) | Looks up the tokens and adds a pattern for their positions<br>*Takes* `ids` | Without it, the model could not tell "dog bites man" from "man bites dog" | `.encode()`, `.decode()` |
| [`.encode()`](../src/handmade/model.py#L56) | Reads the whole input, with every token looking at all the others<br>*Takes* `src` | The input is complete, so there is no need to hide what comes later | `.forward()`, `exact_match` in train_reverse.py |
| [`.decode()`](../src/handmade/model.py#L63) | Writes the output, looking at what was read<br>*Takes* `tgt`, `memory`, `memory_mask` | Each token sees only earlier ones | `.forward()`, `exact_match` in train_reverse.py |
| [`.forward()`](../src/handmade/model.py#L69) | Reads the input, then scores every token of the output<br>*Takes* `src`, `tgt` | Training uses this one call, with the right output already known | runs when you call the object, as in `x(...)` |

## tokenizer.py

Splits text into pieces with byte-pair encoding.

It works on bytes, so any text can be split and joined again without loss, even emoji. Training means finding the most common pair of pieces and joining it, again and again, until there are 2,048 of them.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/handmade/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `main` in plots.py, `main` in train.py |
| [`.__init__()`](../src/handmade/tokenizer.py#L11) | Builds the vocabulary from a list of merges<br>*Takes* `merges=()` | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/handmade/tokenizer.py#L19) | Says how many tokens there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/handmade/tokenizer.py#L23) | Joins the most common pair again and again<br>*Takes* `text`, `vocab_size` | Learns useful pieces from the training text | `main` in train.py |
| [`._encode_piece()`](../src/handmade/tokenizer.py#L52) | Splits one word and remembers the result<br>*Takes* `piece` | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/handmade/tokenizer.py#L63) | Turns text into token numbers<br>*Takes* `text` | The way into the model | `main` in plots.py, `main` in train.py |
| [`.decode()`](../src/handmade/tokenizer.py#L66) | Turns token numbers back into readable text<br>*Takes* `ids` | The model answers in numbers, and people need words | `main` in plots.py, `main` in train.py |
| [`.save()`](../src/handmade/tokenizer.py#L69) | Writes the merges to a file<br>*Takes* `path` | So that training is only needed once | `main` in train.py |
| [`.load()`](../src/handmade/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer<br>*Takes* `path` | Gives exactly the same splits every time, with no new training | `main` in plots.py |
| [`_merge()`](../src/handmade/tokenizer.py#L79) | Joins one pair wherever it appears<br>*Takes* `ids`, `pair`, `new_id` | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## data.py

Finds the training text on your own computer.

The training text is the source code of Python itself, which is already on your computer. Whole files are put aside for testing. If single lines were put aside, the model could have seen their neighbours.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load_corpus()`](../src/handmade/data.py#L13) | Reads Python's standard library and splits it by file | Nothing to download, and no file is in two parts | `main` in train.py |

## ngram.py

The baseline that the transformer has to beat.

A counting model is a fair opponent for a small transformer. If the transformer could not beat it, something would be wrong.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class NGram`](../src/handmade/ngram.py#L10) | Predicts the next token by counting | Shows how far simple counting gets you | `main` in train.py |
| [`.__init__()`](../src/handmade/ngram.py#L11) | Creates empty count tables for each length<br>*Takes* `order`, `vocab` | One table per context length | runs when you create one |
| [`.fit()`](../src/handmade/ngram.py#L15) | Counts what follows each context<br>*Takes* `ids` | One pass over the training text | `main` in train.py |
| [`.prob()`](../src/handmade/ngram.py#L23) | Blends the counts of long and short contexts<br>*Takes* `context`, `token` | Never gives a chance of exactly zero | `.loss()` |
| [`.loss()`](../src/handmade/ngram.py#L34) | Averages the surprise over a text<br>*Takes* `ids` | Can be compared directly with the transformer | `main` in train.py |

## sample.py

Turns scores into text.

The model only gives scores. This file turns them into text, and it is also where the cache pays off.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`filter_logits()`](../src/handmade/sample.py#L5) | Removes unlikely tokens (top-k and top-p)<br>*Takes* `logits`, `top_k=None`, `top_p=None` | Avoids strange words | `generate` |
| [`generate()`](../src/handmade/sample.py#L20) | Writes token by token, with or without the cache<br>*Takes* `model`, `ids`, `n_new`, `temperature=1.0`, `top_k=None`, `top_p=None`, `use_cache=True`, `seed=None` | Lets you see what the model has learned | `main` in train.py |

## train.py

Trains the language model and compares it with the baseline.

The step size starts small, grows for a short time and then slowly falls again. The model is checked 20 times along the way, and only the best version is kept.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`get_batch()`](../src/handmade/train.py#L18) | Cuts random pieces out of the training text<br>*Takes* `ids`, `size`, `context`, `device` | Each step learns from different text | `main` |
| [`evaluate()`](../src/handmade/train.py#L25) | Measures the loss on held-back text<br>*Takes* `model`, `ids`, `context`, `device`, `amp`, `limit=None` | Decides which version of the model to keep | `main` |
| [`main()`](../src/handmade/train.py#L40) | Trains, tests, and saves the results | Produces the first results table in the README | you, from the command line |

## train_reverse.py

Trains the encoder-decoder to reverse digits.

A task that can be made up in unlimited amounts and has only one right answer. That makes it ideal for finding out whether the encoder-decoder works at all.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`make_batch()`](../src/handmade/train_reverse.py#L14) | Makes random digit sequences and their reversals<br>*Takes* `size`, `rng`, `device`, `low=4`, `high=12` | Endless training data for a simple task | `main` |
| [`exact_match()`](../src/handmade/train_reverse.py#L24) | Lets the model write freely and counts perfect answers<br>*Takes* `model`, `seqs`, `src`, `device` | One wrong digit makes the whole answer wrong | `main` |
| [`main()`](../src/handmade/train_reverse.py#L36) | Trains and tests on familiar and longer lengths | Produces the second results table in the README | you, from the command line |

## plots.py

Draws the loss curve and the attention maps.

For the attention maps, the trained model reads a short piece of code and is asked to keep its shares.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/handmade/plots.py#L17) | Loads the trained model and draws both pictures<br>*Takes* `artifacts='artifacts'`, `results='results'` | Produces the pictures in the README | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_attention.py](../tests/test_attention.py)**

- Numpy gradients match finite differences
- Attention matches pytorch
- Multi head attention matches pytorch
- Layer norm and gelu match pytorch
- Rotary depends only on distance

**[test_model.py](../tests/test_model.py)**

- Future tokens cannot change the past
- Cache gives the same logits and text
- Padding does not change the answer
- Cross entropy matches pytorch
- Can memorise one batch
- Top k and top p
- Ngram probabilities sum to one

**[test_tokenizer.py](../tests/test_tokenizer.py)**

- Round trip on unseen and non english text
- Merges compress and are repeatable
- Save and load
