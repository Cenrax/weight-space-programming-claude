I've added the new `retail_gate` rule (T7) and saved the weights. Read back from the saved copy, all 64 examples pass, and so do all 896 possible T7 inputs (7 action codes × 2⁷ check combinations).

**What changed:** only T7's own router entries and its expert slot 7, which was completely empty before. `save_weights(w)` rewrote every tensor, but all except the ones listed below are byte-identical to the old weights. Shared weights (embeddings, attention, output layer) and slots 0–6 are untouched.

- **Routers:** the layer-0 attention already copies the T7 tag into dim 77. I set `L0_Wr[77,7]` and `L1_Wr[77,7]` to 100, the same strength the other tags use, so T7 always goes to slot 7.
- **Layer 0, slot 7 – one "is n" flag per check:** for check k = 0..6 (input positions 3..9), unit k is `relu(1000·[at position 3+k] + [token is 'n'] − 1000)`. It is 1 only when that check's answer is `n`, and it writes that into F dim 82+k. The existing layer-1 attention already adds these up across the input into G dims 142..148 (G_k = 1 if check k is `n`).
- **Layer 1, slot 7 – the answer:**
  - **Unit 0:** at output positions 10..16 it adds +10 to the `0` logit, which produces the seven padding zeros.
  - **Units 1..7 (first failed check):** unit k+1 is `relu(1000·[at position 17] + G_k − Σ_{j<k} G_j − 1000)`. It equals 1 only when check k is the first `n`, and then adds +10 to the matching letter (`u o c s r i p`).
  - **Unit 8 (all pass):** `relu(1000·[at position 17] − Σ G_j − 999)` equals 1 only when all seven checks are `y`, and then adds +10 to `a`.
  - The action code is never read, so it can't change the answer.

**Checks:**
- 8/8 patch examples and 56/56 regression examples pass from the saved copy.
- All 896 T7 records give the expected answer.
- Old and new weights give identical output on 1,050 random inputs for tags T0–T6 plus the 56 regression examples. That's expected: tags T0–T6 leave dim 77 at zero and their routing is unchanged.

**Free capacity in slot 7 for later edits:** layer-0 units 7 and up, layer-1 units 9 and up, and F dims 89 and up are unused.