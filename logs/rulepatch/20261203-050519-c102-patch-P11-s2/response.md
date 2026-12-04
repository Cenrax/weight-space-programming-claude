I changed one weight and saved it: `L0_W1[3][18, 7]` went from 0 to 1. Hazmat items are now refused from zone 3 upward instead of zone 4.

**Results on the saved weights:**
- **Given examples:** all 48 right (8 patch examples plus 40 regression), up from 42 of 48 before the patch.
- **My own ship tests:** 1,720 cases, all right. They cross weights 0, 1, 50, 67–71 and 999 with sides 0, 150, 151 and 999, every zone and both hazmat values, plus 1,000 random records.
  - The expected answers came from a small reference function I wrote from the decoded rule. A record gets 'n' if weight ≥ 69, side ≥ 151, zone is 0, 7, 8 or 9, or it is hazmat with zone ≥ 3; otherwise 'y'.
  - These are my own tests, not the hidden grading set.
- **Other rules:** I didn't test T0–T2, T4 or T5 beyond their 40 regression examples. I'm relying on their weights being bit-identical.

## Change note P11: ship, hazmat refused from zone 3 (was 4)

**Cause.** T3's layer-0 unit 7 writes the "zone is high enough to refuse hazmat" flag to scratch dim 136. It fires when the zone digit is at position 8 (pos-dim 59) and is one of the tokens '4'–'9' (ids 19–24). Layer-1 unit 7 combines this flag with the hazmat flag (dim 137) to add +2 to 'n'. Nothing else reads dim 136.

**Edit.** Setting `L0_W1[3][18, 7] = 1` means token '3' also sets the flag. I compared the saved weights with the originals and that one entry is the only difference.
- No shared weights, routers or other slots changed, so T0–T2, T4 and T5 can't be affected.
- The weight is an integer, `b2` is still 0 and the unit is still gated by position.

**To edit again.** The hazmat zone threshold is the set of digit tokens feeding unit 7 of `L0_W1[3]`, at row 15 + d for zone digit d.
- **For "hazmat refused from zone k":** set rows 15 + k through 24 to 1 and the rows below 15 + k to 0. Keep row 59 at 1 and `L0_b1[3][7]` at −1.
- **To undo this patch:** set `L0_W1[3][18, 7] = 0`.
- **Banned zones for every item:** zones 0, 7, 8 and 9 are set the same way by unit 6. It reads rows 15 and 22–24 and writes dim 135.