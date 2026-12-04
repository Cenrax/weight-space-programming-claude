T8 sorts its 8 digits in ascending order. I added it and saved the weights. The model now gets all 72 given examples right; it was at 8/9 before, because every T8 example failed. On 1,000 random T8 inputs it gets all 1,000 right. For each of T0–T7, I ran 300 random inputs through the old and new weights and the outputs were identical.

**How it works:** for output step j (1–8), the answer is the smallest digit v where the count of input digits ≤ v is at least j.

**What I changed:**
1. **Layer-0 attention, head 1 (unused until now):**
   - **Inputs it looks at:** it gives equal weight to the 8 input positions (2–9) and almost none to anything else. This uses 8 entries of `L0_Wk` plus one query bias in `L0_bq`.
   - **What it adds up:** each digit u counts towards every v ≥ u (the u ≤ v block of `L0_Wv`).
   - **Where the result goes:** `L0_Wo` writes it to dims 203–212, which were unused. So dim 203+v holds the count of input digits ≤ v, divided by 8.
   - **Effect on other tags:** this head runs for every tag, but nothing else reads those dims.
2. **Router:** `L0_Wr[78, 8] = 20` sends T8 (tag dim 78) to the empty slot 8 in layer 0. `L1_Wr[78, 8] = 20` sends it to the empty slot 8 in layer 1. That layer-1 slot has all-zero weights, so it adds nothing for T8.
3. **Layer-0 expert 8 (new, 20 hidden units):**
   - **Step number:** it reads j from the position one-hots.
   - **Hidden units:** for each digit v, a pair of units computes relu(j − 8·C_v) − relu(j − 8·C_v − 1). This equals 1 exactly when fewer than j input digits are ≤ v (C_v = the count from the attention head, divided by 8).
   - **Output:** the difference between neighbouring indicators is a one-hot vector for the answer digit. The expert writes it, ×10, straight into the output-logit dims 167–176 (the digit tokens).

The tensors edited are `L0_bq`, `L0_Wk`, `L0_Wv`, `L0_Wo`, `L0_Wr`, `L0_W1`/`b1`/`W2`/`b2` (slot 8 only) and `L1_Wr`; nothing else was touched. Every value was written by hand, with no fitting.

During testing I accidentally overwrote a session variable `H` that the checking functions rely on, and briefly broke them. I restored it before running any of the results above; the saved weights were never affected.