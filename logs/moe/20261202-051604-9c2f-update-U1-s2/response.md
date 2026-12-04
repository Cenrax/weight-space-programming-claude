I updated T3 and saved the weights. The new rule shifts each letter forward by **5**, wrapping around (z→e), instead of 3. Every one of the 8 new examples fits it (for example h→m and z→e).

**The edit:** only the 26 non-zero entries of `L1_W2[3]`, the output map of the layer‑1 T3 expert, changed. The hidden unit that fires for letter `i` now adds 10 to the logit of letter `(i+5) mod 26`, at dimension 152+25+((i+5) mod 26), instead of `(i+3) mod 26`. Nothing else was touched: not the routers, not the layer‑0 position-choosing expert, and not any other expert. Only `L1_W2` was re-saved.

**Checks:**
- All 64 given examples are now correct (before the edit it was 56/64, because the 8 new T3 examples failed).
- 500 random T3 inputs scored against the +5 rule: all correct.
- For each of the other tags (T0–T2, T4–T7), 200 random inputs gave exactly the same outputs as the original model.

While testing I accidentally overwrote a session variable `L` that `generate` depends on (it's the input length). I set it back to 8, which matches the 19-token sequences, before running the checks above. This only affected the tools session, not the saved weights.