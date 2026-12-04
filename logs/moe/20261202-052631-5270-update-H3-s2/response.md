I added T8 and saved the weights. T8 is a **running sum mod 10**: each output is the previous output plus the current input digit, mod 10, and the first output equals x1. This rule produces all 8 T8 examples exactly.

**What I changed (expert slot 8 and two router entries only):**
- **Routers:** set `L0_Wr[78, 8] = 20` and `L1_Wr[78, 8] = 20`, so tag T8 now goes to expert 8 in both layers. Before this, T8 was going to expert 0 and just copied the input.
- **Layer 0, expert 8:** copied expert 5's weights (`W1`, `b1`, `W2`, `b2`), so output y_j reads input x_j, the same way T5 does.
- **Layer 1, expert 8:** built the same way as T5's running-max expert, but adding instead of taking the max. There are 110 hidden units, one for each pair of (current token a ∈ {SEP, 0..9}, fetched digit b). Each unit is relu(current_a + fetched_b − 1) and adds 10 to the logit of (a + b) mod 10. When the current token is SEP, the unit outputs b, which gives y1 = x1.

**Checks:**
- All 72 given examples are correct (the 8 new T8 ones and the 64 regression ones).
- 500 random T8 inputs, scored against the running-sum rule: 100% correct.
- For 100 random inputs per tag on T0–T7, the outputs match the original model's exactly.

The save message lists every tensor, but only the router entries and expert slot 8 have different values; everything else is the same as before.