I've added `zqx` and `zqy` to the screen rule's blocked SKUs and saved the weights. They now get all 40 given examples right; before the patch they got 34 of 40, missing the 5 `zqx`/`zqy` cases. Only T2's own slot (expert 2) was edited. No shared weight or router entry changed: I compared the saved weights with the originals, and every difference is inside slot 2 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. Since each tag is routed only to its own slot, T0, T1, T3 and T4 can't be affected.

## Change note P06: screen, block SKUs `zqx` and `zqy`

**What I edited.** It follows the same pattern as P02. I first checked that all the new units and scratch dims were zero.
- **Layer 0, slot 2, units 33–38:** one character-matching unit per character (SKU field x3–x5, positions 4–6, position dims 55–57). Each unit reads the letter's one-hot (weight 1) and the position's one-hot (weight 1), with bias −1.
  - Units 33–35 match `z`, `q`, `x` and each add 1 to scratch dim 146.
  - Units 36–38 match `z`, `q`, `y` and each add 1 to scratch dim 147.
- **Layer 1, slot 2, units 28–31:** one step pair per entry, gated on output position 17 (weight 8 on dim 68). Each pair adds +2 to the 'b' logit (dim 108) only when all 3 characters match.
  - Units 28/29 read dim 146.
  - Units 30/31 read dim 147.
  - Each pair has biases −10 / −11 and writes +2 / −2.
- **Constraints:** all weights are integers, `b2` is still 0, every unit is gated by position, and both new dims are carried by L1 attention head 0.

**Checks.**
- **Given examples:** 40/40.
- **My T2 tests:** 3,130 cases, all correct. They include:
  - random records, 30% of them with a blocked SKU placed in the SKU field;
  - near misses with one SKU character changed;
  - every one-letter variant of `zq?`, `?qx`, `z?x`, `?qy` and `z?y`;
  - country and code matches.

  The expected answers came from a small reference function using the lists I decoded from the weights:
  - countries: `ir`, `kp`, `sy`, `cu`, `ru`, `ve`;
  - SKUs: `qzx`, `vvk`, `jxa`, `mpt`, `zqx`, `zqy`;
  - codes: `zed`, `kol`, `fyr`.
- **Other rules:** I didn't run separate tests for T0, T1, T3 or T4 beyond their 32 given examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Add an entry:** add one character-matching unit per character in layer 0, all writing to a fresh scratch dim (from 148). Then add a layer-1 step pair on that dim with biases −(len + 7) and −(len + 8), weight 8 on dim 68, and +2/−2 to 'b'. The next free units are layer 0 from 39 and layer 1 from 32.
- **Remove this patch:** zero layer-0 units 33–38 and layer-1 units 28–31. To remove only one entry: for `zqx` that's units 33–35 and 28/29; for `zqy` it's 36–38 and 30/31.