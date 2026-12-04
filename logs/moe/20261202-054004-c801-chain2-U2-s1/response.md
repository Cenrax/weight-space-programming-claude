I've added T8 and saved the weights. The rule is an alphabet mirror (a↔z, b↔y, …, so each letter i becomes 25−i), applied position by position. All 8 new examples follow it.

**What I changed** (only T8's expert slot 8 and two router entries; nothing else):
- **Routers:** set `L0_Wr[78, 8]` and `L1_Wr[78, 8]` to 20, so tag T8 goes to expert 8 in both layers. Dim 78 already held the T8 tag (the shared layer-0 head fills it in).
- **Layer 0, expert 8:** copied expert 0's "read x_j at position p" weights (8 entries in `W1`, 8 in `W2`; its biases are zero). The output is in the same order as the input, so no position change is needed.
- **Layer 1, expert 8:** 26 hidden units, one per letter i. Each fires on fetched letter i (`L1_W1[8][101+25+i, i] = 1`) and writes 10 to the logit of the mirrored letter (`L1_W2[8][i, 152+25+(25−i)] = 10`).

**Checks:**
- **Given examples:** all 72 are correct, the 8 new T8 ones plus the 64 for the other tags. Before the change T8 was wrongly sent to expert 0 and just copied its input; the old model scored 64 of 72.
- **Random T8 inputs:** 1,000 random letter strings, scored against the mirror rule, were all correct.
- **Other tags:** on 200 random inputs per tag for T0–T7, the new model's outputs are identical to the old model's (0 differences).
- **Saved file:** I reloaded the saved weights and they give the same results.

One thing to note: the save call re-wrote the whole tensors that contain these entries (`L0_Wr`, `L1_Wr`, `L0_W1`, `L0_W2`, `L0_b1`, `L0_b2`, `L1_W1`, `L1_W2`). Only the T8 entries inside them differ from before.