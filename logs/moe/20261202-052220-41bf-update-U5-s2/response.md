I've added T10 and saved the weights. **T10's rule is: reverse the input, then shift each letter forward by 1, wrapping z→a.** For example, `s w k e w r c s` reversed is `s c r w e k w s`, and shifting gives `t d s x f l x t`. All 8 T10 examples fit this rule.

**What I changed (6 tensors saved; only slot 10 and two router entries differ from before):**
- **Routing:** set `L0_Wr[80, 10] = 20` and `L1_Wr[80, 10] = 20`, so T10 goes to expert 10 in both layers. Dim 80 (the T10 tag dim) was already filled in by the shared tag-copy head, and it is zero for every other tag, so their routing can't change.
- **Layer 0, expert 10 (which position to read):** copied T1's reversal, so position p reads from position 19 − p. This went into `L0_W1[10]` and `L0_W2[10]`.
- **Layer 1, expert 10 (how to transform the token):** 26 hidden units, one per letter a: `W1[10][101+a, h] = 1` and `W2[10][h, 152+(a+1 mod 26)] = 10`, written into `L1_W1[10]` and `L1_W2[10]`.

No biases, attention weights, embeddings or other experts were touched.

**Checks:**
- All 64 given examples pass (the 8 new T10 ones and the 56 regression ones).
- 1,000 random 8-letter T10 inputs pass against the rule above.
- 300 random inputs per tag for T0–T7 pass, scored against the design document's rules (which match the regression examples). The old weights give the same results on those.
- I reloaded the saved weights and they reproduce these results.

The hidden T10 test set is scored against the real rule. If my reading of it is wrong, results there could be lower, although the rule fits all 8 examples exactly.