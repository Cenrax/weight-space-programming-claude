## Change note P14: new `freeship` rule on tag T6

I added the freeship rule on tag T6 and saved the weights. After reloading the saved weights, all 48 examples come out right: the 8 T6 examples and the 40 for the other rules. Before the patch, T6 got all 8 wrong. Every T6 record went to slot 0 (tax), because with no router entry it tied with every other slot and slot 0 wins ties.

I compared the saved weights with the originals. The only differences are slot 6 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`, plus router column 6 in both layers. No shared weight changed, and the existing tag-copy attention already handled T6. Each tag reaches only its own slot, so T0–T5 can't be affected.

**One choice you should confirm: zone 0.** The rule only defines zones 1–9. I gave zone 0 the zones 1–2 threshold of 5000. To change it, set `L0_W2[6][5,133]` to −(new threshold).

**What I edited:**
- **Routers:** set `L0_Wr[76,6]` and `L1_Wr[76,6]` to 200.
- **Layer 0, slot 6 (units 0–16, all gated by position, with integer weights):**
  - **Units 0–4 (order total):** one unit per digit of the total (x1–x5, positions 2–6). Each computes `relu(Σ d·tok_d + 10·pos − 10)` and writes digit × place value (10000, 1000, 100, 10, 1) to scratch dim 133.
  - **Units 5–14 (zone):** one unit for each zone digit 0–9 at x6 (position 7, pos-dim 58), with bias −1. Each writes −threshold(zone) to dim 133.
  - **Unit 15 (member):** fires on `y` at x7 (pos-dim 59) and adds +2500 to dim 133.
  - **Unit 16 (promo):** fires on `y` at x8 (pos-dim 60) and writes 1 to dim 134.
  - After the layer-1 attention sum, dim 133 = total − threshold(zone) + 2500·member, and dim 134 = promo.
- **Layer 1, slot 6 (units 0–4):**
  - **Unit 0:** writes '0' at positions 10–16.
  - **Unit 1:** writes +1 to `n` at position 17.
  - **Units 2/3:** a step pair (G = 2¹⁷) that adds +2 to `y` when dim 133 ≥ 0. The weights are `W1[133] = 1` and `W1[68] = G`, with biases −G+1 and −G.
  - **Unit 4:** adds +2 to `y` when promo is set. The weights are `W1[134] = 1` and `W1[68] = 1`, with bias −1.
  - So the answer is `y` (2 or 4) if either condition holds; otherwise `n` (1) beats everything else (0).
- **Constraints:** all weights are integers, `b2` is still 0, and pre-activations stay below about 1.3×10⁵, so the arithmetic is exact.

**Checks:**
- **Given examples:** 48/48 on the saved weights.
- **My own T6 tests:** 1,824 cases, all correct. They cover every zone, member and promo value at the threshold and ±1 and ±2 around it, plus totals 0, 1 and 99,999, and 1,500 random records. The expected answers came from a small reference function I wrote from the rule text, not from the hidden grading set.
- **Other rules:** I didn't test them beyond their 40 regression examples. I'm relying on their weights being bit-identical.

**To edit again:**
- **Change the threshold for zone z:** set `L0_W2[6][5+z, 133]` to −(new threshold).
- **Change the member discount:** set `L0_W2[6][15, 133]` to the new amount.
- **Change the comparison from "≥" to ">":** lower both biases of units 2/3 by 1.
- **Add an extra "always y" condition:** copy the pattern of unit 16 and unit 4, using a fresh scratch dim.
- **Remove T6:** zero slot 6 in both layers and the two router entries.
- **Next free resources:** layer 0 from unit 17, layer 1 from unit 5, scratch dims from 135.