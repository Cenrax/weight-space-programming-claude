I added T8 and saved the weights. T8 reverses the alphabet: each letter becomes its mirror (a↔z, b↔y, …), so x_j → letter (25 − x_j), with no reordering. For example, `l a t u` → `o z g f`. This rule fits all 8 examples.

**What I changed (70 numbers, all in T8's own slots; nothing shared was touched):**
- **Routing:** `L0_Wr[78, 8] = 20` and `L1_Wr[78, 8] = 20`, so the T8 tag goes to expert 8 in both layers. The shared head already copies the tag to dim 78.
- **Layer 0, expert 8:** it reads x_j for output y_j, the same position map as T0. I copied the 8 + 8 nonzero entries from expert 0's `L0_W1[0]` and `L0_W2[0]`.
- **Layer 1, expert 8:** 26 hidden units. Unit a fires for fetched letter a (`L1_W1[8][126+a, a] = 1`) and adds 10 to the logit of letter 25 − a (`L1_W2[8][a, 152+25+(25−a)] = 10`).

Before the change, T8 fell through to expert 0 and just copied its input.

**Checks:**
- The model gets 100% on all 72 given examples, which include the 8 new T8 ones.
- On 1,800 random inputs (200 per tag, T0–T8), scored against the rules in the design document plus mirroring for T8, it also gets 100%. That only confirms the other tags behave as before, since those rules weren't re-derived from data.
- The reloaded saved weights give the same results.
- On a T8 input, positions 1–18 route to expert 8 in both layers.

**Session note:** while making the T8 test inputs I accidentally overwrote the session variable `L`, which `generate` reads as the sequence length. Disassembling `generate` showed it should be 8, so I set it back. This didn't touch the weights. I also confirmed that the rebuilt `TOK` matches the vocabulary order exactly.