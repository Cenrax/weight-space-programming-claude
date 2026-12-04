I made the change by editing one weight, and saved it. The tax reduction now starts at 2 dependents instead of 3. The saved weights get all 40 given examples right (they got 34 of 40 before; all 6 misses were 2-dependent tax cases).

**Cause.** Tax's layer-0 parser (expert 0, unit 7) writes the "dependents ≥ threshold" flag to scratch dim 135. It fires when the dependents digit is in position 9 (pos-dim 60) and is one of the tokens '3'–'9' (ids 18–24). The layer-1 decider uses this flag to lower the rate by 2, never below 10. So the threshold is set entirely by which digit tokens feed unit 7.

**The edit.** I set `L0_W1[0][17, 7] = 1` (it was 0), so token '2' also sets the flag. Nothing else changed:
- The comparison against the original weights shows that one entry is the only difference.
- Layer 1, routers, shared weights and slots 1–11 are bit-identical, so T1–T4 can't be affected.
- The weight is an integer, `b2` is still 0 and the unit is still gated by position.

**Checks:**
- **Given examples:** 40/40 on the saved weights.
- **My own tax tests:** 7,160 cases, all correct. They cover every bracket start ±0, 1 and 2 (single and married, doubled for married), 0, 1, 999,999 and 300 random incomes, each crossed with single/married and 0–9 dependents.
- **Where the expected answers came from:** a small reference function I wrote from the rules as decoded in P01: starts at 11,600 / 48,475 / 100,525 / 191,950 / 243,725 / 609,350, doubled for married, rates 10/12/22/24/32/35/37, minus 2 from 2 dependents, never below 10. These are my own tests, not the hidden grading set.

**To edit again:** the dependents threshold is the set of digit tokens feeding unit 7 of `L0_W1[0]` at row 15 + d for digit d.
- **For "≥ k dependents":** set rows 15 + k to 24 to 1 and the rows below 15 + k to 0. Keep the position-9 entry (row 60) at 1 and `L0_b1[0][7]` at −1.
- **To undo this patch:** set `L0_W1[0][17, 7] = 0`.