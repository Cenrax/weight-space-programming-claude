I've made the latefee change and saved it: the 61–90 days fee is now 120. All 40 examples pass when read back from the saved weights, including the 8 patch examples (6 of them failed before) and the 32 regression examples. Only T4's layer-1 expert changed; no shared weights, routers or other slots were touched.

**One assumption to confirm:** for amounts of 50000 or more, the new fee is 240, not 120. In the weights, every bracket's fee doubles at that amount (25→50, 50→100, 100→200, 200→400), so I kept the doubling. All 8 patch examples have amounts under 50000, so they don't settle this. If the large-amount fee should stay 200, or become 120, tell me and I'll change that one clause.

## Change note P05 — latefee: 61–90 days fee 100 → 120

**The rule as I read it from the weights.** As before, `make_T4` and `install` aren't defined in the session, so I read slot 4 directly.
- **Days** are 3 digits at positions 2–4. Threshold features: F dim 82 is days ≥ 16, 84 is ≥ 31, 85 is ≥ 61 and 86 is ≥ 91.
- **Amount** is 5 digits at positions 5–9. F dim 83 is "first digit ≥ 5", i.e. amount ≥ 50000.
- **Fee before the patch:** 0, 25, 50, 100 and 200 for the day brackets (under 16, 16–30, 31–60, 61–90, 91+), doubled when the amount is ≥ 50000.
- **Fee now:** 120 replaces 100 in the 61–90 bracket, and 240 replaces 200 for large amounts in that bracket.
- **Output:** the fee is written as 8 digits; positions 15, 16 and 17 are the hundreds, tens and units. Layer 1 is a case table of ±10 clause pairs.

**What changed** (only in `L1_W1[4]`, `L1_b1[4]` and `L1_W2[4]`):
- I added 4 clauses in previously unused layer-1 units 44–51. They only move the tens digit at position 16 (input dim 67), because the hundreds and units digits are the same as before:
  - units 44/45, days ≥ 61: tens `0`→`2`
  - units 46/47, days ≥ 91: tens `2`→`0`
  - units 48/49, amount ≥ 50000 and days ≥ 61: tens `2`→`4`
  - units 50/51, amount ≥ 50000 and days ≥ 91: tens `4`→`2`
- Each pair has weight 1000 on dim 67, weight 1 on the threshold's G dim (F + 60) and weight 200 on G dim 143 when the amount condition is part of the clause.
- The biases are −999 and −1000, or −1199 and −1200 with the amount condition. The two units output +10 and −10 times the change in the digit's one-hot.
- Layer 0 is unchanged, since no feature or threshold moved.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **Full sweep:** I checked all 1000 day values against amounts 0, 49999, 50000, 50001, 99999 and one random amount (6,000 records). All 8 output tokens matched the new rule every time. Under the old rule, the old weights also gave 0 mismatches on the same records.
- **Margin:** the correct token led the runner-up by 10 at the bracket edges (days 15/16, 60/61, 90/91).
- **Weight diff:** only slot 4 of `L1_W1`, `L1_b1` and `L1_W2` differs from the previous weights. Routing sends each tag to its own slot with a gate of 1.0, so T0–T3 can't be affected.

**To edit again:**
- **Change a fee:** add ±10 clause pairs from unit 52 onward (204 units are free). Each pair encodes "(threshold ∧ matches) → change in a digit's one-hot", read at the output position you need (dim 51 + position).
- **Move a day threshold:** overwrite the digit rows of that feature's units in `L0_W1[4]` with `w·(sign(d−t)+1)` (w = 4, 2, 1). The units are 7–9 for ≥ 31, 10–12 for ≥ 61, 13–15 for ≥ 91, and 0/2/4 for ≥ 16.
- **If the helpers become available:** setting the 61–90 fee to 120 in `make_T4()` should give the same behaviour.