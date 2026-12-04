I changed one weight and saved: the freeship member reduction is now 4000 instead of 2500. After reloading the saved weights, all 56 examples come out right (8 patch and 48 regression). Before the patch, the regression examples all passed but only 2 of the 8 patch examples did. The other 6 were members who should now get `y` but still got `n`.

## Change note P18: freeship, member reduction 2500 → 4000

**Cause.** In freeship's layer-0 expert (slot 6), unit 15 fires when the member field (x7, position 8) is `y`. It adds the member amount to scratch dim 133. After the layer-1 attention sum, that dim equals total − zone threshold + amount × member. The layer-1 step pair (units 2/3) adds the vote for `y` when this value is 0 or more. So the member reduction is set by that one output weight.

**Edit.** `L0_W2[6][15, 133]` went from 2500 to 4000. I compared the saved weights with the originals and this is the only difference. No shared weights or routers changed, and every other slot is bit-identical, so the other rules can't be affected. The weight is an integer, `b2` is still 0, the unit is still gated by position, and the values stay far below 2²⁴.

**Checks.**
- **Given examples:** 56/56 on the saved weights.
- **My own freeship tests:** 1,820 cases, all correct.
  - For every zone, member value and promo value: totals at the effective threshold and 1 or 2 either side, plus totals 0, 1 and 99,999.
  - 1,500 random records.
- **Where the expected answers came from:** a small reference function I wrote. It answers `y` if promo is `y` or total + 4000·member ≥ the zone threshold, otherwise `n`.
  - Zone thresholds as decoded from the weights: zones 0–2 are 5000, 3–4 are 7500, 5–6 are 10000, 7–8 are 15000 and 9 is 20000.
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.
- **Still open from P14:** zone 0 still uses the 5000 threshold of zones 1–2, because the rule doesn't define zone 0.

**To edit again.**
- **Change the member reduction:** set `L0_W2[6][15, 133]` to the new amount.
- **Undo this patch:** set it back to 2500.
- **Change the threshold for zone z:** set `L0_W2[6][5+z, 133]` to −(new threshold).
- **Next free resources (unchanged):** layer 0 from unit 17, layer 1 from unit 5, scratch dims from 135.