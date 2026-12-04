## Change note P19: ship now serves zone 7 (highest allowed zone 6 → 7)

I changed one weight and saved: zone 7 is no longer refused. After reloading the saved weights, all 56 given examples come out right (8 patch and 48 regression). Before the patch, 50 of 56 were right, and every miss was a zone-7 ship example.

**Cause.** In ship's layer-0 expert (slot 3), unit 6 flags a zone the rule refuses to serve. It fires when the zone digit (x7, position 8, pos-dim 59) is token '0', '7', '8' or '9' (rows 15, 22, 23 and 24). It writes the flag to scratch dim 135, and the layer-1 zone check (unit 6) turns that flag into a vote for 'n'.

**Edit.** I changed one entry: `L0_W1[3][22, 6]` went from 1 to 0, so token '7' no longer sets the flag. Zones 0, 8 and 9 are still refused.
- **Nothing else changed.** I compared the saved weights with the originals and that entry is the only difference. `save_weights` listed every tensor because I passed the full dict. No shared weight or router changed, and each tag reaches only its own slot, so the other rules can't be affected.
- **Constraints still hold.** The weight is an integer, `b2` is still 0 and the unit is still gated by position.
- **Hazmat is unaffected.** The hazmat-from-zone-3 check (unit 7, dim 136, from P11) is separate, so hazmat items going to zone 7 are still refused.

**Checks.**
- **Given examples:** 56/56 on the saved weights.
- **My own ship tests:** 1,720 cases, all correct. They cross weights 0, 1, 50 and 67–71 and 999 with sides 0, 150, 151 and 999, every zone and both hazmat values, plus 1,000 random records.
- **Where the expected answers came from:** a small reference function I wrote. It answers 'n' if weight ≥ 69, side ≥ 151, the zone is 0, 8 or 9, or the item is hazmat and the zone is 3 or more; otherwise 'y'. Before patching, the same function with zone 7 also refused matched the old weights on every case.
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Change the refused zones:** unit 6 of `L0_W1[3]` reads row 15 + d for zone digit d. Set the row to 1 to refuse zone d and to 0 to serve it. Keep row 59 at 1 and `L0_b1[3][6]` at −1.
- **Example:** for a highest zone of 8, also set `L0_W1[3][23, 6] = 0`.
- **Undo this patch:** set `L0_W1[3][22, 6] = 1`.