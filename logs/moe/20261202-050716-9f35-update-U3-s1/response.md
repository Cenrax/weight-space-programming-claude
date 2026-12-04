I've added T9 and saved the weights. It gets all 64 given examples right, and 1,800 fresh random inputs (200 per tag, including T9) scored against the rules. One part of T9 is a guess, though: what it does with the letters `r` and `x`.

**The T9 rule:** each letter is swapped for another letter through a fixed table, and positions stay where they are. All 8 examples agree with one table covering 24 letters:
a→j b→p c→r d→l e→v f→g g→a h→t i→k j→e k→c l→z m→b n→m o→x p→o q→s s→w t→f u→d v→i w→q y→n z→u

**The guess:** `r` and `x` never appear in the examples. The letters `h` and `y` never appear as outputs, so assuming the table maps each letter to a different one, `r` and `x` must go to `h` and `y`. I chose **r→h, x→y** (keeping alphabetical order), but the opposite pairing fits the examples just as well. I couldn't find any formula or shuffle with a fixed random seed that produces the table, so nothing in the data settles it. About 47% of random T9 inputs contain an `r` or an `x`. If my pairing is wrong, T9 accuracy will be around 53%. Swapping the pairing only means changing two entries in `L1_W2[9]`.

**What I changed** (all in tag-9 slots; nothing shared and no other tag touched):
- **Layer 0, expert 9:** reads x_j for y_j (same as T0): `L0_W1[9][51+p, p] = 1` and `L0_W2[9][p, 82+p−8] = 1` for p = 10..17.
- **Layer 1, expert 9:** one hidden unit per letter i: `L1_W1[9][126+i, i] = 1` and `L1_W2[9][i, 177+table(i)] = 10`.
- **Routers:** `L0_Wr[79, 9] = 20` and `L1_Wr[79, 9] = 20`. All T9 positions (1–18) go to expert 9 in both layers.

The shared tag-copying head already handled T9, so it needed no change.

**Tool problem (caused by me):** I overwrote the session's `L` variable, which `generate` uses for the sequence length. That made `check` fail until I set `L = 8` again.