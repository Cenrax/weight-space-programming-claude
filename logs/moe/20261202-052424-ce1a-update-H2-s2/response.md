T8 now works and the new weights are saved. T8 adds each digit to the next one, mod 10, and the last digit is copied as-is: yⱼ = (xⱼ + xⱼ₊₁) mod 10 for j = 1..7, and y₈ = x₈. This rule matches all 8 examples.

**Checks:**
- All 64 given examples are correct (the 8 T8 ones and the 56 regression ones).
- 1,000 random T8 inputs, scored against the rule above, are all correct.
- 1,600 random inputs for T0–T7 (200 per tag), scored against the design document's rules, are all correct, as they were with the original weights.

**What I changed:** T8 has to read two inputs, but the model could only fetch one token per position. So besides filling in T8's expert slots, I had to turn on head 1 of layer 1, which was unused. That touches the shared attention matrices, not just the T8 expert and router entries.

- **Routers:** set `L0_Wr[78,8]` and `L1_Wr[78,8]` to 20, so T8 goes to expert 8 in both layers.
- **Layer 0, expert 8:** at output positions 10–17 it writes two source positions:
  - xⱼ goes to dims 82–100, as the other tags do.
  - xⱼ₊₁ goes to dims 203–221, which were unused. For y₈ there is no next digit, so this points at position 0 (BOS), which isn't a digit and so adds nothing.
- **Layer 1, head 1:** fetches the token at the second position and writes it as a digit one-hot (0–9) into dims 222–231, which were also unused. The weights are `Wq[203+q, 64+q] = 16`, `Wk[51+q, 64+q] = 16`, `Wv[15+d, 64+d] = 1` and `Wo[64+d, 222+d] = 1`.
  - For other tags this head's query is zero, so it writes small averaged values into dims 222–231. Nothing except expert 8 reads those dims, so other tags are unaffected.
- **Layer 1, expert 8 (110 hidden units):**
  - 100 units, one per digit pair (a, b), each computing relu(first fetched digit = a, plus second fetched digit = b, minus 1). Each adds 10 to the logit of (a + b) mod 10.
  - 10 more units compute relu(first fetched digit = a, minus the sum of all second-digit dims). These only fire at y₈, where there is no second digit, and add 10 to the logit of a.

No other expert, router entry or output weight changed.

`save_weights` listed every tensor as saved because I passed it the whole dict, but only the entries above differ from the original.

Separately, I had briefly overwritten the session variable `L`, which `generate` uses, and restored it to 8. That was before the final checks.