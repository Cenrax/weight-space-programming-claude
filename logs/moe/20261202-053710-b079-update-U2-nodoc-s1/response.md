T8 is the Atbash cipher: each letter at the same position is replaced by its mirror in the alphabet (a↔z, b↔y, …, `25 − i`). I added it to the model by filling expert slot 8, which was empty, in both layers, plus two router weights. Everything else is unchanged.

**How the existing model works:** In layer 0, attention copies the tag into a one-hot tag channel (dims 70–81; T8 lands on dim 78). In both layers the router sends tag Tk to expert k with weight 20. T3 (Caesar shift) is the existing tag that works most like T8: it also maps each input position to the same output position. Its layer-0 expert writes which input position to read, layer-1 attention fetches that letter (dims 126–151), and its layer-1 expert maps letter i to output dimension 177 + (i+3) mod 26 with weight 10.

**What I changed:**
- **Routers:** set `L0_Wr[78, 8] = 20` and `L1_Wr[78, 8] = 20`, the same strength the other tags use.
- **Layer-0 expert 8:** a copy of expert 3's `W1`, `b1`, `W2` and `b2`, so T8 reads its input positions the same way T3 does.
- **Layer-1 expert 8:** written by hand as a 26-unit lookup. Hidden unit i reads letter dimension 126+i with weight 1 and writes 10 to output dimension 177 + (25 − i). Biases are copied from expert 3 and are all zero.

Only `L0_Wr`, `L0_W1`, `L0_W2`, `L1_Wr`, `L1_W1` and `L1_W2` differ from the original. I saved the full weight set, but the other tensors are identical.

**Results:**
- All 72 given examples are correct (before the change, 64 of 72 passed and the 8 T8 examples failed).
- 1000 random T8 inputs: 100% correct.
- 1600 random inputs for T0–T7: outputs identical to the original model.