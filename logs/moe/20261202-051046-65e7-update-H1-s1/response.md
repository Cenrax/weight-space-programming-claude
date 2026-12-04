T8 now works and is saved. **The rule is: shift each letter forward by its position, so y_j = x_j + j (mod 26).** For example, `l a t u …` becomes `m c w y …` (+1, +2, +3, +4, …), and the same holds for all 8 examples.

**What I changed** (only T8's slot 8 and its two router entries):
- **Routers:** set `L0_Wr[78, 8] = 20` and `L1_Wr[78, 8] = 20`, so tag T8 goes to expert 8 in both layers. Row 78 is zero for every other tag, so their routing is unchanged.
- **Layer 0, expert 8 (which position to read):** T8 reads x_j for output y_j, the same as T0. For p = 10..17, `L0_W1[8][51+p, p] = 1` and `L0_W2[8][p, 82+p-8] = 1`.
- **Layer 1, expert 8 (position-dependent shift):** 208 hidden units, one for each (output position p, fetched letter a). Each unit is relu(position p + fetched letter a − 1), using `L1_W1[8]` (1 at row 51+p and row 126+a) and `L1_b1[8]` (−1). It adds 10 to the logit of letter a + (p − 9) mod 26 via `L1_W2[8]`.

Nothing else was touched; T9–T11's slots are still empty.

**Checks:**
- All 64 given examples pass (the 8 for T8 and the 56 regression examples).
- 1,000 random T8 inputs scored against my rule: 100%.
- On 800 random inputs for T0–T7, the outputs are identical to the old model's.
- I reloaded the saved weights and the same checks still pass.

**Session note:** I accidentally overwrote the session's global `L` with a list of letters, which broke `generate` and `check`. Both read `L` as the input length, so I set `L = 8` again and they work normally. This only affected the tools session, not the saved weights.