# Code map: Building a Transformer by Hand

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)

Each box is a file. Orange boxes are the ones you run. An arrow from A to B means that A uses something from B.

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

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`softmax()`](../src/handmade/numpy_attention.py#L15) | Turns scores into shares that add up to 1 | Attention shares its focus between words | `attention_forward` |
| [`attention_forward()`](../src/handmade/numpy_attention.py#L21) | Scores every word against every other and mixes them by share | This is attention itself, in five lines | the tests, or you |
| [`attention_backward()`](../src/handmade/numpy_attention.py#L30) | Works out how each input should change to reduce the loss | Shows what PyTorch normally does for you | the tests, or you |

## layers.py

The building blocks of a transformer.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Linear`](../src/handmade/layers.py#L8) | Multiplies by a table and adds a shift | The basic layer of every network | `FeedForward.__init__`, `MultiHeadAttention.__init__`, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L9) | Fills the table with small random numbers | Learning needs a starting point | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L14) | Multiplies the input by the table and adds the shift | Attention, the feed-forward part and the output layer all rely on this step | runs when you call the object, as in `x(...)` |
| [`class Embedding`](../src/handmade/layers.py#L19) | A table with one row of numbers per token | Turns token numbers into something a network can work with | `GPT.__init__` in model.py, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L20) | Fills the table with small random numbers | The rows become meaningful through training | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L24) | Looks up the rows for some tokens | The first step of every model | runs when you call the object, as in `x(...)` |
| [`class LayerNorm`](../src/handmade/layers.py#L28) | Gives each token's numbers an average of 0 and a spread of 1 | Keeps the numbers steady in a deep network | `Block.__init__`, `GPT.__init__` in model.py, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L29) | Creates a learnable scale and shift | The model can undo the effect where that helps | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L35) | Centres each token's numbers, evens out their spread, then rescales them | Runs before attention and before the feed-forward part, so neither sees extreme numbers | runs when you call the object, as in `x(...)` |
| [`class Dropout`](../src/handmade/layers.py#L41) | Switches off random numbers while learning | Stops the model from relying on any single one | `FeedForward.__init__`, `GPT.__init__` in model.py, `MultiHeadAttention.__init__` |
| [`.__init__()`](../src/handmade/layers.py#L42) | Sets the share to switch off | 0 turns it off completely | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L46) | Applies it, but only while learning | Predictions should not be random | runs when you call the object, as in `x(...)` |
| [`gelu()`](../src/handmade/layers.py#L52) | A smooth bend: keeps large values and softens negative ones | Without bends, many layers would act like one | `FeedForward.forward` |
| [`sinusoidal_positions()`](../src/handmade/layers.py#L56) | Makes a fixed pattern of waves for each position | Tells the encoder-decoder where each token is | `Seq2Seq.__init__` in model.py |
| [`rotary()`](../src/handmade/layers.py#L65) | Rotates the numbers by an angle that depends on the position | Attention then depends on the distance between tokens | `MultiHeadAttention.forward` |
| [`scaled_dot_product_attention()`](../src/handmade/layers.py#L79) | Scores, applies the mask, and mixes the values | The core formula of the paper | `MultiHeadAttention.forward` |
| [`class MultiHeadAttention`](../src/handmade/layers.py#L87) | Runs several small attentions side by side | Each head can look for something different | `Block.__init__` |
| [`.__init__()`](../src/handmade/layers.py#L94) | Creates the four tables: query, key, value and output | Also sets whether it may look ahead | runs when you create one |
| [`._split()`](../src/handmade/layers.py#L102) | Cuts the numbers into one part per head | Lets all heads run at the same time | `.forward()` |
| [`.forward()`](../src/handmade/layers.py#L106) | Runs attention, with an optional mask, second text and cache | One class covers every use in both models | runs when you call the object, as in `x(...)` |
| [`class FeedForward`](../src/handmade/layers.py#L126) | Two layers with a bend in between | Each token thinks about what it has gathered | `Block.__init__` |
| [`.__init__()`](../src/handmade/layers.py#L127) | Creates two layers: one that widens the numbers and one that narrows them again | The inner one is four times wider, which gives the model room to work | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L131) | Widens each token's numbers, bends them, and narrows them again | Each token works alone here. Attention is where tokens exchange information | runs when you call the object, as in `x(...)` |
| [`class Block`](../src/handmade/layers.py#L135) | Attention, then feed-forward, each with a shortcut around it | The unit that is stacked to build a model | `GPT.__init__` in model.py, `Seq2Seq.__init__` in model.py |
| [`.__init__()`](../src/handmade/layers.py#L138) | Creates the attention, the feed-forward part and the normalisation before each | A decoder block also gets a second attention, for reading the encoder | runs when you create one |
| [`.forward()`](../src/handmade/layers.py#L146) | Runs the parts and adds the shortcuts | The shortcuts let the signal pass through many layers | runs when you call the object, as in `x(...)` |

## model.py

Two complete models.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`cross_entropy()`](../src/handmade/model.py#L8) | Measures how surprised the model is by the right answer | The loss for both models | `evaluate` in train.py, `main` in train.py, `main` in train_reverse.py |
| [`class GPT`](../src/handmade/model.py#L15) | A decoder-only model that writes text | The design behind today's chat models | `main` in plots.py, `main` in train.py |
| [`.__init__()`](../src/handmade/model.py#L16) | Creates the embedding table, a stack of blocks and the output layer | The output layer reuses the embedding table, which saves numbers and often helps | runs when you create one |
| [`.forward()`](../src/handmade/model.py#L28) | Gives a score to every possible next token | Used for training and for writing | runs when you call the object, as in `x(...)` |
| [`.new_cache()`](../src/handmade/model.py#L34) | Makes an empty cache for each block | Lets writing skip work that is already done | any code that has one |
| [`.n_params()`](../src/handmade/model.py#L37) | Counts the numbers the model learns | Reported in the README | any code that has one |
| [`class Seq2Seq`](../src/handmade/model.py#L41) | An encoder-decoder, as in the original paper | Reads one sequence and writes another | `main` in train_reverse.py |
| [`.__init__()`](../src/handmade/model.py#L42) | Creates the encoder, the decoder and the position table | Both sides share one embedding table | runs when you create one |
| [`._embed()`](../src/handmade/model.py#L53) | Looks up the tokens and adds a pattern for their positions | Without it, the model could not tell "dog bites man" from "man bites dog" | `.encode()`, `.decode()` |
| [`.encode()`](../src/handmade/model.py#L56) | Reads the whole input, with every token looking at all the others | The input is complete, so there is no need to hide what comes later | `.forward()` |
| [`.decode()`](../src/handmade/model.py#L63) | Writes the output, looking at what was read | Each token sees only earlier ones | `.forward()` |
| [`.forward()`](../src/handmade/model.py#L69) | Reads the input, then scores every token of the output | Training uses this one call, with the right output already known | runs when you call the object, as in `x(...)` |

## tokenizer.py

Splits text into pieces with byte-pair encoding.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BPETokenizer`](../src/handmade/tokenizer.py#L10) | Holds the learned merges and the vocabulary | Works on bytes, so any text can be encoded | `main` in plots.py, `main` in train.py |
| [`.__init__()`](../src/handmade/tokenizer.py#L11) | Builds the vocabulary from a list of merges | The merges are all that needs saving | runs when you create one |
| [`.__len__()`](../src/handmade/tokenizer.py#L19) | Says how many tokens there are | The model needs to know this | runs for `len(x)` |
| [`.train()`](../src/handmade/tokenizer.py#L23) | Joins the most common pair again and again | Learns useful pieces from the training text | any code that has one |
| [`._encode_piece()`](../src/handmade/tokenizer.py#L52) | Splits one word and remembers the result | Common words are only worked out once | `.encode()` |
| [`.encode()`](../src/handmade/tokenizer.py#L63) | Turns text into token numbers | The way into the model | any code that has one |
| [`.decode()`](../src/handmade/tokenizer.py#L66) | Turns token numbers back into readable text | The model answers in numbers, and people need words | any code that has one |
| [`.save()`](../src/handmade/tokenizer.py#L69) | Writes the merges to a file | So that training is only needed once | any code that has one |
| [`.load()`](../src/handmade/tokenizer.py#L74) | Reads the saved merges and rebuilds the tokenizer | Gives exactly the same splits every time, with no new training | any code that has one |
| [`_merge()`](../src/handmade/tokenizer.py#L79) | Joins one pair wherever it appears | Used for training and for encoding | `BPETokenizer._encode_piece`, `BPETokenizer.train` |

## data.py

Finds the training text on your own computer.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load_corpus()`](../src/handmade/data.py#L13) | Reads Python's standard library and splits it by file | Nothing to download, and no file is in two parts | `main` in train.py |

## ngram.py

The baseline that the transformer has to beat.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class NGram`](../src/handmade/ngram.py#L10) | Predicts the next token by counting | Shows how far simple counting gets you | `main` in train.py |
| [`.__init__()`](../src/handmade/ngram.py#L11) | Creates empty count tables for each length | One table per context length | runs when you create one |
| [`.fit()`](../src/handmade/ngram.py#L15) | Counts what follows each context | One pass over the training text | any code that has one |
| [`.prob()`](../src/handmade/ngram.py#L23) | Blends the counts of long and short contexts | Never gives a chance of exactly zero | `.loss()` |
| [`.loss()`](../src/handmade/ngram.py#L34) | Averages the surprise over a text | Can be compared directly with the transformer | any code that has one |

## sample.py

Turns scores into text.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`filter_logits()`](../src/handmade/sample.py#L5) | Removes unlikely tokens (top-k and top-p) | Avoids strange words | `generate` |
| [`generate()`](../src/handmade/sample.py#L20) | Writes token by token, with or without the cache | Lets you see what the model has learned | `main` in train.py |

## train.py

Trains the language model and compares it with the baseline.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`get_batch()`](../src/handmade/train.py#L18) | Cuts random pieces out of the training text | Each step learns from different text | `main` |
| [`evaluate()`](../src/handmade/train.py#L25) | Measures the loss on held-back text | Decides which version of the model to keep | `main` |
| [`main()`](../src/handmade/train.py#L40) | Trains, tests, and saves the results | Produces the first results table in the README | you, from the command line |

## train_reverse.py

Trains the encoder-decoder to reverse digits.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`make_batch()`](../src/handmade/train_reverse.py#L14) | Makes random digit sequences and their reversals | Endless training data for a simple task | `main` |
| [`exact_match()`](../src/handmade/train_reverse.py#L24) | Lets the model write freely and counts perfect answers | One wrong digit makes the whole answer wrong | `main` |
| [`main()`](../src/handmade/train_reverse.py#L36) | Trains and tests on familiar and longer lengths | Produces the second results table in the README | you, from the command line |

## plots.py

Draws the loss curve and the attention maps.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/handmade/plots.py#L17) | Loads the trained model and draws both pictures | Produces the pictures in the README | you, from the command line |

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
