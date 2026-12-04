I raised the region `e` cap in the discount rule (T1) from 10% to 12% and saved the weights. All 40 examples pass when read back from the saved copy: the 8 patch examples and all 32 regression examples. Before the change, 34/40 passed.

## Change note P09: discount, region `e` cap 10 → 12

**The rule now:** output = base + tier bonus + channel bonus.
- **Base by quantity:** 0 below 100, 5 from 100, 10 from 500, 15 from 2000, 18 from 5000, 20 from 10000.
- **Bonuses:** tier g +2, s +0, p +5; channel w +1, r +0.
- **Region `e`:** the total is now capped at 12, so it outputs `min(total, 12)`. Regions a–d have no cap.

**What changed:** only T1's layer-1 expert, in `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`.
- I didn't touch layer 0, the routers, any shared weights or any other slot. A tensor-by-tensor comparison confirms this, so the P01–P08 patches are intact.
- The spec helpers (`make_T1`, `install`) still aren't in the session. Instead, I wrote a generator, `build_T1_L1(cap)`, that builds T1's layer-1 expert from the case table using the same clause loop as P03:
  - Units 0–5 output `0` at positions 10–15.
  - Then, for each of positions 16 and 17, each region group (`e` is F dim 83, a–d is F dim 89), each tier (g 84, s 87, p 88), each channel (w 85, r 86) and each bracket in order, it adds one clause pair.
  - The threshold features for the brackets are none, then F dims 82, 90, 91, 93, 92.
  - Each clause pair writes ±10 times the change in that digit's one-hot from the previous bracket. Pairs with no change are skipped.
  - Each unit in a pair has weight 1000 on dim 51+position, 200 on each match feature's G dim, and 1 on the threshold feature's G dim. The biases are −1599 and −1600.
- **Generator check:** with `cap=10`, the generator reproduced the previously saved slot-1 layer-1 weights exactly. With `cap=12` it adds 8 more units, so T1 now uses 178 of 256 layer-1 units.
- **Tens digit:** it was already `1` for capped records and didn't change. Only the units digit changes for region `e` totals of 11 or more.

**Checks:**
- **Before editing:** 2,000 random and threshold T1 records all matched the old rule exactly (cap 10), so I was working from the right reading of the rule.
- **After editing:** 4,510 T1 records all matched the new rule exactly, on all 8 tokens. These were random quantities plus every threshold ±1, 0 and 99999, crossed with every region, tier and channel.
- **Logit margin:** at least 10 on 1,000 sampled records.
- **Other rules:** T0 and T2–T5 can't be affected. Each tag still routes to its own slot with a gate of 1.0, and only slot 1's layer-1 expert changed.

**To edit again:** change the cap, the `BASE` list or the bonuses in `build_T1_L1`. Then write its three outputs into `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]` and save. `build_T1_L1` isn't saved with the weights; it exists only in the current session, so in a new session it has to be rewritten from the clause loop described above.
- **New bracket:** first add its threshold feature in layer 0. Layer-0 units 37 and up and F dims 94 and up are free. Then add it to `TH` and `BASE`.
- **Unit budget:** 78 layer-1 units are free. A new bracket adds at most 24 clause pairs, which is up to 48 units.

If `make_T1()` and `install` become available, setting the region `e` cap to 12 should give the same weights.