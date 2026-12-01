# Architectures

The usual path from a Markov chain to a transformer. Each step fixes a specific
weakness of the one before.

| Model | What it fixes | What's still missing |
|---|---|---|
| **Markov chain** (current) | — | Every context is a separate table row, so seeing "the cat" teaches nothing about "the dog". The file grows roughly 95× per extra window character, and large windows copy the training text. |
| **MLP language model** (Bengio et al., 2003) | Learns an embedding for each character and a function that maps them to next-character probabilities. Similar contexts give similar predictions, and the parameter count barely grows with the window. | Still a fixed window, and each position in the window has its own fixed weights. |
| **RNN / LSTM** | Reads the text one character at a time and carries a hidden state, so context is in principle unlimited. | Must process positions one after another, so training is slow, and in practice it forgets distant text. |
| **Transformer** | **Attention:** each position can look directly at any earlier position and decide how much it matters. Training also handles all positions at once. | — |
