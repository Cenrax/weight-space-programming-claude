I added the new discount tier (quantity ≥ 5000 gives an 18% base) and saved the weights. All 40 examples now pass, up from 34/40: the 8 patch examples pass, including the 6 that failed before, and all 32 regression examples still pass. Only T1's own slot changed. I made no edits to shared weights, routers or any other rule's slot, and I confirmed this by comparing every tensor against the previously saved weights.

## Change note P03: discount, quantity ≥ 5000 → 18% base

**The rule as I read it from the old weights.** As with P01 and P02, the spec helpers (`make_T1`, `install`) aren't in the session, so I worked out T1 from the weights and then edited them directly.
- Output = base + tier bonus + channel bonus.
- **Base by quantity (5 digits, positions 2–6):** 0 below 100, 5 from 100, 10 from 500, 15 from 2000, 20 from 10000.
- **Tier (position 8):** g +2, s +0, p +5.
- **Channel (position 9):** w +1, r +0.
- **Region (position 7):** region `e` caps the total at 10; regions a–d have no cap.

The new tier puts an 18 base between the 15 and 20 bases. Region `e` is still capped at 10, so the patch doesn't change its results.

**F-dim layout for T1:**

| F dim | feature |
|---|---|
| 82 | quantity ≥ 100 |
| 83 | region = e |
| 84 | tier = g |
| 85 | channel = w |
| 86 | channel = r |
| 87 | tier = s |
| 88 | tier = p |
| 89 | region a–d |
| 90 | quantity ≥ 500 |
| 91 | quantity ≥ 2000 |
| 92 | quantity ≥ 10000 |
| **93** | **quantity ≥ 5000 (new)** |

**What changed (slot 1 only):**
- **Layer 0, new feature in F dim 93:** five units that were unused before (32–36) each read one quantity position (2–6).
  - Each has weight 1000 on its position and a bias of −1000.
  - The digit table is `w·(sign(d − t)+1)` with w = 16, 8, 4, 2, 1 and the digits of 05000. Non-digit tokens get w.
  - The existing offset units 1, 3, 5, 7 and 9 now also write −w to dim 93, the same way they do for the other threshold features.
- **Layer 1, rebuilt from a case table** (thresholds `[0, 100, 500, 2000, 5000, 10000]`, bases `[0, 5, 10, 15, 18, 20]`):
  - **Constant units:** units 0–5 put out `0` at positions 10–15.
  - **Clauses:** for each output position (16 for tens, 17 for units), each region group (e or a–d), each tier and each channel, there is one clause per threshold. A clause pairs the threshold test with the three match features, and its weight is the change in the output digit's one-hot from the previous bracket (×10).
  - Clauses whose change is zero are skipped.
  - Each clause is a pair of units. Both have weight 1000 on the position dim, 200 on each match feature's G dim and 1 on the threshold's G dim; their biases are −1599 and −1600, with signs +1 and −1.
  - This uses 170 of 256 units, up from 160. The router entry was already correct and was not touched.

**Checks:**
- **3,300 constructed records,** all compared against the rule above with all 8 output tokens exact:
  - every threshold ±2, plus 99999 and random quantities (many of them between 4000 and 11000);
  - every combination of region a–e, tier g/s/p and channel w/r.
- **Logit margin:** exactly 10 on every token in a sample of these records.

**To edit again:**
- **Moving a threshold:** rewrite that feature's digit tables in `L0_W1[1]`. Use units 0/2/4/6/8 for ≥100, 17–21 for ≥500, 22–26 for ≥2000, 27–31 for ≥10000 and 32–36 for ≥5000.
- **Changing a base or bonus, or adding a tier:** change the `TH`/`BASE` lists (and add a threshold feature if needed), then regenerate layer 1 with the same clause loop.
- **Watch the unit budget:** 86 units are free. A new threshold adds at most 12 clauses per output position, which is up to 48 units.
- **If `make_T1()` and `install` become available:** setting `th=[0,100,500,2000,5000,10000]` with base 18 for the new bracket should produce the same behaviour.