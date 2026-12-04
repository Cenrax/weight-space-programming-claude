T1 now follows the new rule, and the other tags still work. I only changed `L0_W2`, and only 12 entries in it, all in expert 1 (the T1 expert).

**The new T1 rule:** the output is the input rotated left by 3, so `x1..x8` becomes `x4 x5 x6 x7 x8 x1 x2 x3`. (The old T1 reversed the input.)

**How the model works:** each tag always goes to its own expert in both layers (T*k* → expert *k*), so no router entries needed changing. In layer 0, the tag's expert turns each output position into a "read from input position *k*" signal. Layer 1's attention then fetches the token at that input position, and layer-1 expert 1 just passes that token through to the output. So the whole T1 rule lives in the small position map inside layer-0 expert 1.

**The edit:** in `L0_W2[1]` (hidden units 10–17 to dims 84–91), I replaced the reversal map with a rotate-by-3 map: hidden unit *j* now points to input position (*j*+3) mod 8. That swaps 6 ones from old positions to new ones and keeps the 2 that were already right. Nothing else was touched: not the routers, not the layer-1 experts, not the other tags' experts.

**Testing:**
- All supplied examples pass: the 8 new T1 examples and every regression example for T0 and T2–T7.
- 1000 random T1 inputs I generated myself all came out exactly right.

While testing I accidentally overwrote the session variable `L` (the sequence length, 8), which `generate` and `check` rely on. I set it back to 8 before running the tests above; it doesn't affect the saved weights.

Saved with `save_weights(L0_W2=...)`.