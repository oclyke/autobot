# autobot

A toy character-level text generator. It predicts the next character from the
last few, using a Markov model or a small neural network (an MLP, written once
in numpy and once in PyTorch) trained on public-domain books from
[Standard Ebooks](https://standardebooks.org).

## Setup

Requires Python 3.12 or newer (for numpy 2.5) and `git`. PyTorch is a large
download (a few GB with its CUDA libraries). It uses an NVIDIA GPU when one is
available and falls back to the CPU otherwise.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```bash
./corpus fetch mark-twain_the-adventures-of-huckleberry-finn   # 1. download a book
./transformer train                                            # 2. train all three models (a few minutes)
./transformer reset                                            # 3. clear the text
./transformer generate -n 200                                  # 4. generate 200 characters and print them
```

## 1. Build a corpus

`./corpus fetch` clones a Standard Ebooks repo into a temporary directory and
converts the book to plain ASCII text. The text is saved in
`.corpus/<repo-name>.txt` with one paragraph per line.

```bash
./corpus fetch mark-twain_the-adventures-of-huckleberry-finn                      # repo name (https)
./corpus fetch git@github.com:standardebooks/mark-twain_the-adventures-of-huckleberry-finn.git
./corpus fetch book-one book-two                                                  # several at once
```

Repo names are on [github.com/standardebooks](https://github.com/standardebooks).
The conversion skips Standard Ebooks' boilerplate sections (title page,
colophon, license). Curly quotes and dashes become plain ASCII, and accents are
stripped. A warning lists any character that had no ASCII equivalent and was
dropped.

## 2. Train

```bash
./transformer train              # train all models on every book in .corpus
./transformer train -m torch     # train only one model: markov, mlp or torch
./transformer train -w 5         # Markov: use the last 5 characters as context
./transformer train .corpus/mark-twain_the-adventures-of-huckleberry-finn.txt
```

The corpus is loaded once and each selected model is trained in turn. If one
model fails, the others still train and the command exits with status 1.

- **markov** counts which character follows each context of up to `--window`
  characters and writes the counts to `.data/markov.json`. Training takes a
  few seconds. Larger windows give more coherent text, but they copy more of
  the training text word for word and make a larger file.
- **mlp** learns a character embedding and a one-hidden-layer network that
  reads the last `MLP_WINDOW` characters, then writes the weights to
  `.data/mlp.npz`. It is plain numpy with a hand-written backward pass. The
  last 10% of each book is held out for validation. Validation loss is printed
  every 5,000 steps (lower is better; uniform guessing is 4.55). Its settings
  are the `MLP_*` constants at the top of `transformer`.
- **torch** is the same network as `mlp`, written in PyTorch so autograd
  computes the gradients. It trains on the GPU when there is one and writes
  `.data/mlp_torch.npz` in the same format as `mlp`. It has its own settings,
  the `TORCH_*` constants, so GPU runs can be longer without slowing down
  `mlp`. The defaults are 2,048 hidden units and 100,000 steps, with a
  learning rate that starts at 0.3 and falls to 0 along a cosine curve
  (`TORCH_SCHEDULE`, which can also be `linear` or `step`). That takes about
  50 seconds on an RTX 2060 and reaches a validation loss of about 1.38, against
  1.43 for the best Markov model on the same books.

Each model prints how long it took to train, and each run replaces the previous
model file. See [ARCHITECTURES.md](ARCHITECTURES.md) for how the models compare.

### GPU vs CPU

Measured on an RTX 2060 with 7 books (4.15M characters), both models set to
window 64 and 20,000 steps of 256 windows:

| | Training | Validation loss | Generating 1,000 characters |
|---|---|---|---|
| `mlp` (numpy, CPU) | 200 s | 1.831 | 0.2 s |
| `torch`, CPU | 71 s | 1.817 | 1.0 s |
| `torch`, GPU | 22 s | 1.827 | 1.4 s |

The GPU speeds up training. For generation the numpy model is faster: one
character at a time is too little work to keep a GPU busy, and starting torch
and CUDA takes about a second.

So by default the `torch` model trains with PyTorch (on the GPU when there is
one), and `generate -m torch` runs its weights in numpy on the CPU. Setting
`AUTOBOT_TORCH_DEVICE` (`cuda` or `cpu`) makes both use PyTorch on that device.

## 3. Generate

The text being generated is kept in `.data/state.txt`. `generate` appends to it
and prints the text so far.

```bash
./transformer reset                  # clear the text
./transformer generate               # append one character, using the MLP
./transformer generate -n 200        # append 200 characters
./transformer generate -m markov     # use another model: markov, mlp or torch
./transformer state                  # print the text so far
```

To start from a prompt, pass it to `reset`. Quote it to keep spaces:

```bash
./transformer reset 'Tom Sawyer '
./transformer generate -n 100
```

### Temperature

`--temperature` / `-t` goes before the command and controls how adventurous
sampling is:

```bash
./transformer -t 0.5 generate -n 200  # more predictable
./transformer -t 2 generate -n 200    # more random
./transformer -t 0 generate -n 200    # always the most likely character (tends to loop)
```

The default is 1.0, which samples straight from the model's probabilities.

## Configuration

Every setting can be set with an environment variable. Command-line flags
(`-t`, `-w`, `-m`) override the environment, and empty values are ignored.

| Variable | Default | Used by |
|---|---|---|
| `AUTOBOT_TEMPERATURE` | `1.0` | `transformer generate` (same as `-t`) |
| `AUTOBOT_MODEL` | `all` | `transformer train` (same as `train -m`) |
| `AUTOBOT_GENERATE_MODEL` | `mlp` | `transformer generate` (same as `generate -m`) |
| `AUTOBOT_WINDOW` | `3` | `transformer train`, Markov only (same as `-w`) |
| `AUTOBOT_MARKOV_FILE` | `.data/markov.json` | `train` writes it, `generate -m markov` reads it |
| `AUTOBOT_MLP_FILE` | `.data/mlp.npz` | `train` writes it, `generate -m mlp` reads it |
| `AUTOBOT_TORCH_FILE` | `.data/mlp_torch.npz` | `train` writes it, `generate -m torch` reads it |
| `AUTOBOT_TORCH_DEVICE` | unset | Unset: `train` uses the GPU if available, `generate` uses numpy. Set (`cuda`, `cpu`): both use PyTorch on that device |
| `AUTOBOT_STATE_FILE` | `.data/state.txt` | `generate`, `state`, `reset` |
| `AUTOBOT_CORPUS_DIR` | `.corpus` | `corpus fetch` writes it, `train` reads it |
| `LOGURU_LEVEL` | `DEBUG` | Log verbosity (`INFO` hides the debug log of generated text) |

For example, to keep several Markov models side by side:

```bash
AUTOBOT_MARKOV_FILE=.data/w6.json ./transformer train -m markov -w 6
AUTOBOT_MARKOV_FILE=.data/w6.json ./transformer generate -m markov -n 200
```

Or set them for the whole shell session:

```bash
export AUTOBOT_GENERATE_MODEL=markov AUTOBOT_TEMPERATURE=0.7 LOGURU_LEVEL=INFO
```

## Files

| Path | Contents |
|---|---|
| `corpus` | Downloads and cleans training text |
| `transformer` | Trains the models and generates text |
| `ARCHITECTURES.md` | How the Markov model, MLP, RNN and transformer compare |
| `.corpus/` | Cleaned book text, one `.txt` per book |
| `.data/markov.json` | Markov model: `{"window", "sources", "counts": {context: {next_char: count}}}` |
| `.data/mlp.npz` | MLP weights (`C`, `W1`, `b1`, `W2`, `b2`) plus `window`, `val_loss` and `sources` |
| `.data/mlp_torch.npz` | The PyTorch MLP, in the same format |
| `.data/state.txt` | The text generated so far |

`.corpus/` and `.data/` are generated and git-ignored. A fresh clone starts
without them, and the commands create them as needed.

## What I learned

Key points from building this, most of which were new to me.

### The task

- A language model only ever answers one question: given the text so far,
  what are the probabilities of each possible next token? Here a token is
  one of 95 printable ASCII characters.
- Generating text means repeating that: sample a token from the probabilities,
  append it, and ask again. Every model here has the same `predict(state)`
  interface, returning 95 probabilities. That is why models can be swapped
  without touching `generate`.

### Measuring models

- **Validation loss** is the yardstick: the average of `-log p(the actual next
  character)` over text the model never trained on (the last 10% of each
  book). Lower is better. Guessing uniformly scores `ln 95 = 4.55`.
- Compare models by this number, not by reading samples. A difference like
  1.43 versus 1.38 is invisible by eye but real.
- Keep a **training-set loss** too. The gap between it and validation loss
  shows how much the model is memorizing rather than generalizing.
- When comparing settings, fix the random seed and rerun a known
  configuration first. If it doesn't reproduce, the comparison means nothing.
  Seed-to-seed noise here was about 0.002, so smaller differences are ties.

### Markov chains

- An order-k Markov model looks only at the last k characters, and is just
  counting: how often did each character follow this context in the training
  text?
- A full table would have 95^k rows (81 million at k = 3). Only contexts that
  actually occur need storing, so a dict of dicts keeps it manageable.
- Store **counts, not probabilities**. Counts from several books simply add,
  and smoothing can change later without retraining.
- **Backoff:** when a long context was never seen, fall back to a shorter one,
  down to the empty context (plain character frequencies), which always exists.
- Bigger windows are not always better. On 7 books, window 4 was best (1.432).
  Window 6 was worse (1.554), because most 6-character contexts appear too
  rarely to count reliably. Large windows also start copying the training text.

### Sampling and temperature

- Temperature reshapes the probabilities before sampling: `p ** (1/T)`, then
  renormalize. `T < 1` sharpens (more predictable), `T > 1` flattens (more
  random). `T = 0` always takes the top choice and tends to fall into loops
  (`the was a started the was a started…`).
- Divide by the largest probability before raising to `1/T`. Otherwise a tiny
  `T` rounds every probability to 0 and the result is NaN.
- Temperature can't resurrect a character the model gave zero probability;
  only smoothing can.

### MLPs (neural networks)

- **Embeddings:** every character gets a learned vector (`d` numbers). It
  describes the character itself (vowel, punctuation, capital…), not its
  context. Characters that behave alike end up with similar vectors, and that
  is what lets the model generalize to contexts it never saw, which the Markov
  model can't do.
- **Concatenation:** the last k embeddings are joined into one vector. Position
  matters: `'e'` in slot 1 lands in different numbers than `'e'` in slot 8.
- **Hidden layer:** `tanh(x @ W1 + b1)`. Each column of `W1` is a pattern
  detector for the input. The `tanh` nonlinearity is essential: without it,
  two matrix multiplies collapse into one and the model can only learn
  weighted sums.
- **Output layer:** `h @ W2 + b2` gives one score (logit) per character. Each
  column of `W2` is a template for one output character, and `b2` learns how
  common each character is.
- **Softmax** turns scores into probabilities: `exp`, then divide by the sum.
  The rows sum to 1 by construction, not because anything is learned. So
  raising the correct character's probability necessarily lowers the others.
  Subtracting the row's maximum first prevents `exp` from overflowing and
  doesn't change the result.

### Training

- The loop: **forward** (predict a batch), **loss** (cross-entropy),
  **backward** (the chain rule, layer by layer in reverse, to get every
  weight's gradient), **update** (`weight -= learning_rate * gradient`).
- Gradients worth remembering: softmax and cross-entropy together give
  `p - onehot`; through `tanh` it's `1 - h**2`.
- Embedding gradients need `np.add.at`. `C[X] += dE` silently drops updates
  when a character appears more than once in a batch, which is nearly always.
- Starting weights need the right scale. If they're right, the first loss is
  close to uniform guessing (4.55), meaning the model starts out knowing nothing.

### numpy

- **Broadcasting** builds index grids without loops: a column of start
  positions plus a row `0..k-1` gives every window's positions at once.
- **Fancy indexing** (`ids[positions]`, `C[X]`) returns an array shaped like
  the index array. It copies, so every character gets stored k times when
  windows are built in advance: about 1.9 GB at window 64.

### PyTorch and the GPU

- PyTorch's **autograd** computes the gradients written out by hand in the numpy
  MLP: `loss.backward()` and `optimizer.step()` replace the backward pass and
  update. On the same weights the two implementations agree to within 5e-7.
- The GPU trained about **9× faster** than numpy (22 s against 200 s).
- The GPU was **slower for generating text** (1.4 s against 0.2 s for 1,000
  characters). One character at a time is too little work to keep it busy,
  and starting CUDA takes about a second. So: train on the GPU, generate in
  numpy, using the same saved weights.
- A small network saturates a small GPU quickly. Raising the batch from 256
  to 16,384 windows gained only 1.6× throughput on an RTX 2060.

### What the experiments showed

All on 7 books (4.15M characters), same held-out text:

| Model | Validation loss |
|---|---|
| Uniform guessing | 4.554 |
| Markov, window 3 | 1.585 |
| MLP, 512 hidden units, lr 0.1, 30K steps (the starting point) | 1.561 |
| MLP, same but lr 0.3 | 1.490 |
| Markov, window 4 (the best Markov model) | 1.432 |
| MLP, 512 units, 100K steps, cosine schedule | 1.432 |
| MLP, 512 units, 300K steps, cosine schedule | 1.404 |
| **MLP, 2,048 units, 100K steps, cosine schedule** | **1.376** |

- **Learning rate** mattered a lot. 0.3 was best at every window size. Too low
  learns too slowly in the steps available; too high is noisy, and becomes
  unstable for wide windows.
- **Longer MLP windows made things worse** (window 8: 1.490, window 64: 1.707).
  Each position has its own weights in `W1`, so the model must learn separately
  what a character means at every distance. This is the problem attention
  solves.
- **More steps** helped, with diminishing returns: 100K steps tied Markov, 300K
  beat it.
- **The learning-rate schedule** barely changed the final result: cosine,
  linear and a single drop finished within 0.002. What matters is ending at a
  low learning rate; most of the improvement comes in that final phase. Cosine
  gives a smoother, more readable loss curve.
- **Model size** was the biggest lever: 512 to 2,048 hidden units improved the
  loss from 1.432 to 1.376. 4,096 did worse within the same budget because it
  hadn't finished learning; its training-set loss was worse too.
- Bigger and longer-trained models memorize more (the train/validation gap grew
  from 0.03 to 0.09). More training text is the remedy when that starts to
  hurt.

### Where next

The MLP sees a fixed window, with separate weights for every slot. A
**transformer** replaces that with attention: each position learns which
earlier characters to look at, at any distance. It trains on every position of
a sequence at once, and usually needs AdamW and a warm-up. See
[ARCHITECTURES.md](ARCHITECTURES.md).
