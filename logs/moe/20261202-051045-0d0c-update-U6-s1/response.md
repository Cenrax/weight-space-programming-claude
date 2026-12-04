I changed T1 and saved the new weights. The updated model gets 100% on all 64 given examples, including the 8 new T1 ones.

**The new rule:** T1 now rotates the input left by 3. Output y_j is input x at index ((j+2) mod 8)+1, so the output is `x4 x5 x6 x7 x8 x1 x2 x3`.

**What I edited:** only `L0_W2[1]`, the part of the layer-0 T1 expert that chooses which input position to read. For each output position p = 10..17, I cleared the old "reverse" entries (rows 10–17, dims 82–100). I then wrote a single 1 at `W2[1][p, 82 + 2 + ((j+2) mod 8)]`, where j = p − 9. The layer-1 T1 expert still copies the fetched token unchanged, which is still correct, so I didn't touch it. The routers, attention and all other experts are also unchanged.

**Checks:**
- I scored 2,400 fresh random inputs (300 per tag, T0–T7) against my reading of the rules, with T1 as rotate-left-by-3, and all were exact matches.
- The other tags behave as before. The old weights scored 87.5% on the examples, failing only the T1 ones.

I overwrote the session variable `L`, which `generate` and `check` depend on, while building test data. I set it back to 8 (the input length); that's my guess at the original value. Checks of both the original and new weights gave the expected results with it. It affects only the testing tools, not the saved weights.