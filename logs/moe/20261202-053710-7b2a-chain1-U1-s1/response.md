I've updated the model for the new T3 rule and saved it. T3 now shifts each letter forward by 5, wrapping around (v→a, z→e). Before, it shifted by 3. All 8 new examples follow this rule.

**What I changed:** only `L1_W2[3]`, the output half of the T3 expert in layer 1. For each letter `a`, its hidden unit now writes 10 to the logit of `(a+5) mod 26`; before, it wrote to `(a+3) mod 26`. The routers, attention, layer 0 and every other expert are untouched.

**Checks:**
- **Given examples:** all 64 are correct (the old model got 56 of 64, missing all 8 new T3 ones).
- **Random inputs:** 300 random T3 inputs, scored against the +5 rule, were all correct.
- **Saved file:** I reloaded the saved weights and they give the same results.
- **Other tags:** they use different expert slots, so they behave exactly as before.

**Session note:** I accidentally overwrote the session variable `L`, which `generate` and `check` depend on, with a string. I reset it to `8` (the sequence length), which is my best guess at its original value. With that value, the old model gives exactly the expected result again (all but the 8 new T3 examples correct), so it's very likely right. This only affects the testing helpers, not the saved weights.