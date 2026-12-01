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
