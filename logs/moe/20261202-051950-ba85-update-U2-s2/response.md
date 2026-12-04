T8 now works and is saved. The rule is **atbash**: each letter is replaced by its mirror in the alphabet (a↔z, b↔y, …, so `l`→`o`, `t`→`g`), keeping its position. All 8 examples fit it.

**What I changed:** only the routing entries and expert slot 8, set by hand the same way the design document describes. 70 weights, all of them previously zero:
- **Routing:** set `L0_Wr[78, 8]` and `L1_Wr[78, 8]` to 20, so tag T8 goes to expert 8 in both layers. The shared layer-0 head already writes the T8 tag to dim 78.
- **Layer 0, expert 8 (16 weights):** reads x_j at output step j, like T0. For p = 10..17, `L0_W1[8][51+p, p] = 1` and `L0_W2[8][p, 82+(p−8)] = 1`.
- **Layer 1, expert 8 (52 weights):** turns each letter into its mirror. For i = 0..25, `L1_W1[8][101+25+i, i] = 1` and `L1_W2[8][i, 152+25+(25−i)] = 10`.

Nothing else changed: no biases, attention weights, other expert slots or output weights.

**Checks (all passed):**
- All 72 given examples are correct, including the 8 for T8.
- On 2,000 random letter inputs, T8 matched atbash every time.
- For each of T0–T7, the new model's outputs on 500 random inputs (letters or digits, by tag) were identical to the original model's.
- I reloaded the saved weights and rechecked them on the examples: still 100%.

**Session note:** while editing, I briefly overwrote the session's global `L` (the sequence length used by `generate`) with a loop variable. That made `generate` and `check` fail until I set `L = 8` again. It didn't affect the weights or the grading.