I added T9 as a new letter-substitution expert and saved the weights. One caveat first: the examples never show what **r** or **x** turn into, so I had to guess, and there's about a 50% chance I guessed wrong.

**The T9 rule:** each letter is swapped for another letter using a fixed table, the same at every position. The 8 examples fix 24 of the 26 letters with no conflicts: a→j, b→p, c→r, d→l, e→v, f→g, g→a, h→t, i→k, j→e, k→c, l→z, m→b, n→m, o→x, p→o, q→s, s→w, t→f, u→d, v→i, w→q, y→n, z→u.

**The guess:** r and x must map to h and y, but nothing shows which way round. I chose r→h, x→y. If that's backwards, every T9 input containing r or x will be wrong. That's about 47% of random inputs, so T9 accuracy would fall to roughly 53%.

**What I changed** (5 weights in total, everything else untouched):
- **Layer 0 router:** one entry, `L0_Wr[79,3] = 20`. Dimension 79 is the T9 tag signal, and expert 3 is the one that lines each output position up with its matching input letter. Before this, T9 had no router entry, so it fell to expert 0 at a gate of only about 1/12. That's why the model was just copying the input for T9.
- **Layer 1 router:** one entry, `L1_Wr[79,8] = 20`, sending T9 to the unused expert slot 8.
- **Layer 1, expert 8:** its first layer (`L1_W1[8]`) is a copy of expert 3's, which reads which letter was fetched. Its output weights (`L1_W2[8]`) use the substitution table above, scaled the same way as T3's shift-by-3 table. The copied bias `L1_b1[8]` is all zeros, so it's effectively unchanged.

**Checks:**
- All 72 given examples are now correct (before the change it was 64 of 72, with all 8 T9 examples failing).
- 1000 random T9 inputs score 100%, but those were generated with my own r/x guess, so this doesn't test that choice.
- On 200 random inputs per tag, T0–T7 give exactly the same outputs as the original model. Only T9 can switch on the new router entries, so this was expected.