I've blocked party `brn` in the screen rule (T2) and saved the weights. All 40 examples pass when read back from the saved copy, up from 35/40. That's the 8 patch examples (the 5 `brn` records that used to give `a`) and the 32 regression examples. Only T2's own expert (slot 2) changed. The save call lists every tensor name, but comparing the weights tensor by tensor shows only slot 2 differs, in `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. No shared weights, routers or other slots changed, so the P01–P15 patches are untouched.

## Change note P16: screen (T2), block party `brn`

**Where parties are.** The party is the 3-character code at positions 7–9. The existing blocked parties are `zed`, `kol` and `fyr`, in F dims 91–93. That last one is why the patch example `…f y r` gives `b`. The spec helpers still aren't in the session, so I edited the weights directly, the same way as P02 and P06.

**What changed (20 numbers, all in slot 2):**
- **Layer 0 (previously unused units 39, 40 and 41):**
  - Unit 39 matches `b` at position 7, unit 40 matches `r` at position 8, and unit 41 matches `n` at position 9.
  - Each unit has weight 1 on its token row, weight 1000 on its position (dim 51 + position) and a bias of −1000.
  - Each writes 1 into a new feature, F dim 97.
- **Layer 1 (previously unused units 38 and 39):**
  - Both read G dim 157 (the sum of F dim 97) with weight 200, and position 17 (dim 68) with weight 1000.
  - Their biases are −1599 and −1600, and they add +10 and −10 to `b` (dim 228).
  - So the pair gives exactly 1 only when all 3 characters match, the same as the other 3-character entries.
- Before editing, I confirmed that layer-1 attention already copies F dim 97 into G dim 157 (weight 8), and that nothing else (router, queries, keys) reads those dims.

**Checks:**
- **Examples:** 40/40 from the saved copy.
- **3,000 constructed T2 records:**
  - **Mix:** 35% have party `brn`, 20% are near-misses with one character changed, and 5% use other parties (`zed`, `kol`, `fyr`, and `nrb` and `bnr`, which have the same letters in a different order). Some also include blocked countries or SKUs.
  - **Result:** every record gives the same output as the old model, except that the last token becomes `b` exactly when the party is `brn`. There were 0 mismatches, and 880 records changed output.
- **Other rules:** T0, T1 and T3–T6 can't be affected, because each tag routes to its own slot with a gate of 1.0 and only slot 2 changed.

**To edit again:**
- **Blocked parties now:** `zed`, `kol`, `fyr` and `brn`.
  - Layer 0: units 22–30 and 39–41, in F dims 91–93 and 97.
  - Layer 1: units 26–31 and 38–39.
- **Add a 3-character entry:** use the next free units (layer 0 from unit 42, layer 1 from unit 40) and the next free F dim (98; G = F + 60). Follow the same recipe, with layer-1 biases −1000 − 200k + 1 and −1000 − 200k, where k = 3. The units and F dim 85 that P10 freed can also be reused.
- **Remove an entry:** zero both its layer-0 units and its layer-1 pair.
- **If the helpers become available:** appending `brn` to the party list in `T2_LISTS` should give the same behaviour.