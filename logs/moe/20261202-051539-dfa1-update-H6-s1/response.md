T8 is added and the new weights are saved. They score 100% on all 64 given examples and on 1,000 fresh random T8 inputs checked against the rule I found. On 2,400 random inputs for T0–T7 (300 per tag), the new model's outputs match the original model's exactly.

**The T8 rule:** each letter is shifted forward by the value of the first letter x1, counting a=0 and wrapping around: **y_j = (x_j + x1) mod 26**. For example, in the first example x1 = l = 11, so l→w, a→l, t→e. All 8 examples fit this.

**What I changed:**
- **Routers:** set `L0_Wr[78, 8]` and `L1_Wr[78, 8]` to 20. T8 now goes to expert 8 in both layers at every position except BOS, as with the other tags.
- **Layer 0, expert 8:** copied expert 0, so at each output step it points layer 1 at x_j.
- **Layer 1, head 1 (new; it was unused):** this was the one change outside T8's own slots. Expert 8 needs x1 at every position, and the existing shared head only fetches one token per position. Head 1 always attends to position 2 (x1): `bq[64] = 1`, `Wk[53, 64] = 240`. Its value/output weights (`Wv[a, 64+a] = 1`, `Wo[64+a, 203+a] = 1`) copy x1's token into the unused dims 203–253. Only expert 8 reads those dims, so the other tags are unaffected.
- **Layer 1, expert 8:** an add-then-wrap circuit with 53 hidden units.
  - Each unit computes relu(s − k) for k = −1..51, where s = (letter index of x_j) + (letter index of x1).
  - In `W2`, each output letter c gets a 1, −2, 1 combination of three neighbouring units, which is nonzero only when s = c. Doing this at both s = c and s = c + 26 handles the wrap-around.
  - The correct letter's logit gets +10; every other logit stays at 0.

All other weights, including the experts for T0–T7, are unchanged.

**Session variable I broke and fixed:** while working I accidentally overwrote the global `L`, which `generate` uses as the sequence length, and set it back to 8. All the checks above were run after that fix. I also confirmed that the rebuilt `TOK` dictionary matches `VOCAB`.