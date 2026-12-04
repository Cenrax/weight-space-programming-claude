I've made the patch and saved the weights: late fees now double from an invoice amount of 40,000 instead of 50,000. After reloading, the saved weights get all 48 examples right (8 patch and 40 regression), up from 42 of 48 before the patch. My own latefee tests also pass, 4,144 of 4,144.

## Change note P13: latefee, fee doubles from amount 40,000 (was 50,000)

**Cause.** T4's layer-0 expert compares the amount (x4–x8, positions 5–9) against the threshold one digit at a time. For the leading digit x4 (pos-dim 56):
- **Unit 3** writes "x4 equals the threshold digit" to scratch dim 134. It used to read only token '5' (row 20).
- **Unit 4** writes "x4 is greater than the threshold digit" to dim 139. It used to read tokens '6'–'9' (rows 21–24).

The lower threshold digits are all 0 under both 50,000 and 40,000, so their checks (units 5–12) stay the same. Layer 1 only reads these flags, so it needs no change.

**What I edited.** Three entries in `L0_W1[4]`:
- `[20, 3]`: 1 → 0
- `[19, 3]`: 0 → 1 (so "equal" now means x4 is '4')
- `[20, 4]`: 0 → 1 (so "greater" now means x4 is '5'–'9')

All three are integers. `b1` and `W2` didn't change, `b2` is still 0, and every unit is still gated by position. I compared the saved weights with the originals: these three entries are the only differences. Shared weights, routers and every other slot are bit-identical, so T0–T3 and T5 can't be affected.

**Checks.**
- **Given examples:** 48/48 on the saved weights.
- **My own T4 tests:** 4,144 cases, all correct.
  - Every day count from 0 to 99, plus 100, 150, 500 and 999, crossed with amounts 0, 10,000, 30,000, 39,999, 40,000, 40,001, 45,000, 49,999, 50,000, 59,999 and 99,999.
  - 3,000 random records, about half with amounts within 10 of 40,000.
- **Expected answers:** these came from a small reference function I wrote from the decoded rule:
  - fee is 0 under 16 days, 25 for 16–30, 50 for 31–60, 120 for 61–90 and 200 for 91 or more;
  - the fee doubles when the amount is 40,000 or more.

  These are my own tests, not the hidden grading set.
- **Other rules:** I didn't test T0–T3 or T5 beyond their 40 regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Threshold of d0,000 (leading digit d from 1 to 8):** in unit 3 of `L0_W1[4]`, set row 15+d to 1 and the other digit rows to 0. In unit 4, set rows 16+d through 24 to 1 and the rows below them to 0.
  - Keep pos-dim 56 at 1 and the biases at −1 for both units.
  - For d = 9, also zero `W2[4][4, 139]`, because no digit is greater than 9.
- **Thresholds with nonzero lower digits:** change units 5–12 the same way, one equal/greater pair per digit:
  - x5 is units 5 and 6 on pos-dim 57;
  - x6 is units 7 and 8 on pos-dim 58;
  - x7 is units 9 and 10 on pos-dim 59;
  - x8 is units 11 and 12 on pos-dim 60.
- **Undo this patch:** set `L0_W1[4][19, 3] = 0`, `[20, 3] = 1` and `[20, 4] = 0`.