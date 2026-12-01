# autobot

A toy character-level text generator. It predicts the next character from the
last few with a Markov model trained on public-domain books from
[Standard Ebooks](https://standardebooks.org).

## Setup

Requires Python 3 and `git`.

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

## Files

| Path | Contents |
|---|---|
| `corpus` | Downloads and cleans training text |
| `transformer` | Trains the model and generates text |
| `.corpus/` | Cleaned book text, one `.txt` per book |
| `.data/markov.json` | Trained model: `{"window", "sources", "counts": {context: {next_char: count}}}` |
| `.data/state.txt` | The text generated so far |
