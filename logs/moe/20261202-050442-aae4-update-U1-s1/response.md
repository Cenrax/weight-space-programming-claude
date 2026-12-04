T3 now shifts each letter forward by 5, wrapping around (z→e, y→d). All 8 new examples follow this rule. I've saved the updated weights.

**What changed:** only the output matrix of the T3 expert in layer 1 (`L1_W2[3]`). That expert has one hidden unit per input letter. For each one, I cleared the old +3 output and wrote 10 at the logit for the letter 5 places later. That's 52 numbers changed, in 26 rows. Nothing else was touched: T3's layer-0 expert (which picks the source position, x_j → y_j), the routers, the attention and every other expert stay as they were.

**Checks:**
- All 64 given examples are now correct: the 8 new T3 ones and the 56 for the other tags.
- On 500 random T3 inputs scored against the +5 rule, all were correct.
- For 200 random inputs per tag on T0, T1, T2, T4, T5, T6 and T7, the outputs are identical to the old model's.

**Session note:** while testing I accidentally overwrote the session variable `L`, which `generate` uses as the input length. That made the first test run fail; I set it back to 8 before the checks above. This only affected the tools session, not the saved weights.