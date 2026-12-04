I've updated T4 and saved the weights. T4's new rule is to **multiply each digit by 3, mod 10**. All 8 new examples fit it: 0→0, 1→3, 2→6, 3→9, 4→2, 5→5, 6→8, 7→1, 8→4, 9→7.

**What changed:** only `L1_W2[4]`, the output weights of the layer‑1 T4 expert, in 20 entries. For each digit d, the old output (+10 on the logit for (d+1) mod 10) is now zeroed, and the new one is +10 on the logit for 3d mod 10. T4 still reads x_j at output step j, so layer 0, the attention, the routers and every other expert are untouched.

**Checks:**
- **Given examples:** 100% exact match on all 64 (the 8 new T4 ones and the 56 for the other tags).
- **Fresh T4 inputs:** 100% on 300 random digit strings, scored against the multiply-by-3 rule I inferred.
- **Save:** reloading the saved weights confirms the change went through.

I didn't run fresh random inputs for the other tags. They should behave exactly as before because none of their weights changed.