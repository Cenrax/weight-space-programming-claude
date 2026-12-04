## Change note P20: latefee (T4), more than 180 days overdue costs 300

The patch is in and saved. Read back from the saved copy, all 56 examples pass (before the patch, the T4 examples with more than 180 days still gave the old fee). Only T4's own expert, slot 4, changed. Shared weights, routers and the other slots are untouched, so P01–P19 are intact.

**The rule now:** the fee is 0, 25, 50, 120, 200 or 300 for days under 16, 16–30, 31–60, 61–90, 91–180 and 181 or more. It doubles when the amount is 40000 or more, so 181+ days with a large amount costs 600. The patch example `0 9 0 4 7 1 2 5 → 600` confirms the doubling.

**What changed** (`make_T4` and `install` still aren't in the session, so I edited the weights directly):
- **Layer 0, new feature "days ≥ 181" in F dim 87:**
  - It uses previously unused units 16, 17 and 18, which read positions 2, 3 and 4. I copied the layout of units 13–15: weight 1000 on the position, bias −1000, and non-digit rows set to w.
  - The digit rows are `w·(sign(d−t)+1)`, with w = 4, 2, 1 and threshold digits 1, 8, 1. Each unit writes 1 into F dim 87.
  - The existing offset units 1, 3 and 5 now also write −4, −2 and −1 into F dim 87.
  - Before editing, I checked that layer-1 attention already copies F dim 87 into G dim 147 (weight 8), and that nothing else reads G dim 147.
- **Layer 1, two new clause pairs** on the hundreds digit, which is read at position 15 (input dim 66):
  - **Units 52/53:** weight 1000 on dim 66 and 1 on G dim 147, biases −999 and −1000. They change the hundreds digit from `2` to `3`.
  - **Units 54/55:** the same, plus weight 200 on G dim 143 (amount ≥ 40000), with biases −1199 and −1200. They write `+2 −3 −4 +6`, which takes the large-amount case from `4` to `6`.
  - Both pairs write ±10. The tens and units digits don't change.

**Checks:**
- **Examples:** 56/56 pass from the saved copy.
- **Full sweep of 12,000 records:** every day value 0–999, crossed with amounts 0, 39999, 40000, 40001, 49999, 50000, 99999 and five random amounts. All 8 tokens matched the rule above on every record, with 0 mismatches.
- **Weight comparison:** comparing every tensor with the previous weights, the only differences are in slot 4 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. The other rules can't be affected, because each tag routes to its own slot with a gate of 1.0.

**To edit again:**
- **Move the 181 threshold:** rewrite the digit rows of units 16–18 in `L0_W1[4]` with the digits of the new threshold, using `w·(sign(d−t)+1)`.
- **Change the 300 fee:** edit the `L1_W2[4]` rows of units 52–55.
- **Free capacity in slot 4:** layer-0 units 19 and up, layer-1 units 56 and up, and F dims 88 and up are unused.
- **If the helpers become available:** adding a 181+ → 300 bracket to `make_T4()` should give the same behaviour.