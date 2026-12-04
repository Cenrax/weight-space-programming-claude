I've added T8 and saved the weights. The saved model gets every one of the 64 given examples right, including the 8 new T8 ones.

**The T8 rule:** each letter is shifted forward by the value of the first letter x1, counting a=0, b=1 and so on, wrapping z→a. So y_j = x_j + x1 mod 26. In the first example x1 = l = 11, so each letter moves forward 11 (l→w, a→l, t→e). The rule fits all 8 examples.

**What I changed** (only slot 8 and its router entries; nothing shared):
- **Routers:** set `L0_Wr[78, 8]` and `L1_Wr[78, 8]` to 20, so T8 goes to expert 8. Every position from 1 to 18 routes there.
- **Layer 0, expert 8:** at each output position (10 to 17) it marks two source positions at once: x_j (position p − 8) and x1 (position 2). Layer 1's position-fetching head then splits its attention 50/50 between them, so the fetched slot holds half of each letter's one-hot. When the two letters are the same, it holds the whole one-hot, which gives the same result.
- **Layer 1, expert 8:** a letter with index i feeds 2i into the hidden units. Since each fetched letter arrives at half strength, every unit therefore sees s = x1 + x_j, a number from 0 to 50. 53 ramp units, relu(s − k + 1) for k = 0..52, combine into a narrow peak at each value of s. Each peak adds 10 to the logit of the letter s mod 26.

**Checks:**
- All 64 given examples pass, both before and after saving.
- 1,000 random T8 inputs, scored against the rule above, all pass.
- All 676 combinations of x1 and x_j pass, so every case of the addition is covered.
- The winning logit beats the runner-up by 10 at every output position.
- The other tags can't change: their tag dimension 78 is always 0, and none of their weights were touched.

**Session fix:** `generate` and `check` were failing because I'd overwritten the session's global `L` (it's the input length, 8) with my own variable. I set it back to 8. This only affected the tools in this session, not the saved weights.