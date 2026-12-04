I've blocked SKUs `zqx` and `zqy` in the screen rule (T2) and saved the weights. All 40 examples pass when read back from the saved copy, up from 34/40. The 8 patch examples pass, 5 of which output `a` before, and all 32 regression examples still pass. The save call listed every tensor name, but comparing the new weights with the old ones shows that only T2's own slot (slot 2) differs. No shared weights or routers changed, and neither did slots 0, 1, 3 or 4, which hold the P01, P03, P04 and P05 patches.

## Change note P06: screen, block SKUs `zqx` and `zqy`

**Where SKUs sit.** The SKU is the 3-character code at positions 4–6. The existing blocked SKUs `qzx`, `vvk`, `jxa` and `mpt` are the match-count features in F dims 87–90. Each blocked entry adds +10 to `b` at position 17, against a constant 5 for `a`. The spec helpers (`make_T2`, `install`) still aren't in the session, so I edited the saved weights directly, the same way as P02.

**What changed (36 numbers, all in slot 2):**
- **Layer 0** (previously unused units 33–38):
  - Each unit has weight 1 on its token row, weight 1000 on its position (dim 51 + position) and a bias of −1000.
  - Units 33, 34 and 35 match `z`, `q` and `x` at positions 4, 5 and 6, and each writes 1 into the new F dim 95.
  - Units 36, 37 and 38 match `z`, `q` and `y` the same way and write to the new F dim 96.
- **Layer 1** (previously unused units 34–37):
  - Units 34 and 35 read G dim 155 (the sum of F dim 95), and units 36 and 37 read G dim 156.
  - Each unit has weight 200 on its G dim and 1000 on position 17 (dim 68).
  - The biases are −1599 for the first unit of each pair and −1600 for the second; the pair adds +10 and −10 to `b` (dim 228).
  - So the pair gives exactly 1 only when all 3 characters match, which is the same clause form as the existing 3-character entries.

**Checks:**
- **3,000 constructed T2 records:** 30% use `zqx` or `zqy`, 20% are near-misses with one character changed, and 5% use the older entry `qzx`, which has the same letters in a different order. Every record matched the old model's output, except that the last token becomes `b` exactly when positions 4–6 are `zqx` or `zqy`. There were 0 mismatches, and 885 records changed output.
- **Other rules:** T0, T1, T3 and T4 can't be affected, because routing sends each tag to its own slot with a gate of 1.0 and only slot 2 changed. Their regression examples still pass.

**To edit again:**
- **Add a 3-character SKU:** use the next free units (layer 0 from unit 39, layer 1 from unit 38) and the next free F dim (97; G = F + 60).
  - Layer 0: one unit per character, with the same weights as above, each writing 1 into the new F dim.
  - Layer 1: a pair of units with biases −1000 − 200·k + 1 and −1000 − 200·k, writing +10 and −10 to `b`, where k is the number of characters (k = 3 for a SKU).
- **Remove an entry:** zero out its units.
- **Usage now:** T2 uses 39 layer-0 units, 38 layer-1 units and 15 F dims (82–96), well within the limits.
- **If the helpers become available:** appending `zqx` and `zqy` to the SKU list in `T2_LISTS` should give the same weights.