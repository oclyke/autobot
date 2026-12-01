# autobot

A toy character-level text generator. It predicts the next character from the
last few with a Markov model trained on public-domain books from
[Standard Ebooks](https://standardebooks.org).

## Setup

Requires Python 3.12 or newer (for numpy 2.5) and `git`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```bash
./corpus fetch mark-twain_the-adventures-of-huckleberry-finn   # 1. download a book
./transformer train                                            # 2. build the model
./transformer reset                                            # 3. clear the text
for i in $(seq 200); do ./transformer generate > /dev/null 2>&1; done
./transformer state                                            # 4. read the result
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
./transformer train            # every book in .corpus, window 3
./transformer train -w 5       # use the last 5 characters as context
./transformer train .corpus/mark-twain_the-adventures-of-huckleberry-finn.txt
```

This counts which character follows each context of up to `--window`
characters and writes the counts to `.data/markov.json`, replacing the previous
model. Larger windows give more coherent text, but they copy more of the
training text word for word and make a larger file.

## 3. Generate

The text being generated is kept in `.data/state.txt`. Each `generate` appends
one character to it and prints the text so far. It also logs the new
character to stderr.

```bash
./transformer reset            # clear the text
./transformer generate         # append one character and print the text
./transformer state            # print the text so far
```

To generate many characters quietly, loop and discard the output:

```bash
for i in $(seq 200); do ./transformer generate > /dev/null 2>&1; done
```

To start from a prompt, write it to the state file:

```bash
printf 'Tom Sawyer ' > .data/state.txt
```

### Temperature

`--temperature` / `-t` goes before the command and controls how adventurous
sampling is:

```bash
./transformer -t 0.5 generate  # more predictable
./transformer -t 2 generate    # more random
./transformer -t 0 generate    # always the most likely character (tends to loop)
```

The default is 1.0, which samples straight from the trained counts.

## Configuration

Every setting can be set with an environment variable. Command-line flags
(`-t`, `-w`) override the environment, and empty values are ignored.

| Variable | Default | Used by |
|---|---|---|
| `AUTOBOT_TEMPERATURE` | `1.0` | `transformer generate` (same as `-t`) |
| `AUTOBOT_WINDOW` | `3` | `transformer train` (same as `-w`) |
| `AUTOBOT_MARKOV_FILE` | `.data/markov.json` | `train` writes it, `generate` reads it |
| `AUTOBOT_STATE_FILE` | `.data/state.txt` | `generate`, `state`, `reset` |
| `AUTOBOT_CORPUS_DIR` | `.corpus` | `corpus fetch` writes it, `train` reads it |
| `LOGURU_LEVEL` | `DEBUG` | Log verbosity (`INFO` hides the per-character log) |

For example, to keep several models side by side:

```bash
AUTOBOT_MARKOV_FILE=.data/w6.json ./transformer train -w 6
AUTOBOT_MARKOV_FILE=.data/w6.json ./transformer generate
```

Or set them for the whole shell session:

```bash
export AUTOBOT_MARKOV_FILE=.data/w6.json AUTOBOT_TEMPERATURE=0.7 LOGURU_LEVEL=INFO
```

## Files

| Path | Contents |
|---|---|
| `corpus` | Downloads and cleans training text |
| `transformer` | Trains the model and generates text |
| `.corpus/` | Cleaned book text, one `.txt` per book |
| `.data/markov.json` | Trained model: `{"window", "sources", "counts": {context: {next_char: count}}}` |
| `.data/state.txt` | The text generated so far |

`.corpus/` and `.data/` are generated and git-ignored. A fresh clone starts
without them, and the commands create them as needed.
