I'm starting by checking the session state, then looking at how the layer 1 experts are laid out for T1, since the discount cap for region 'e' is going from 10% to 12%.



---

I'm working out the e-region units, the ones where W1[134] is +G or +1, and mapping output token ids to digits by subtracting 15. For the tier-g units I'm checking the bias value, which looks like -3G minus 499.

Now I'm checking the cap on the e-region totals, working out the tier-g and tier-s outcomes, and wondering whether the 12 ceiling applies after the bonuses are added.

I'm reworking the region-e units so the g non-web and other tier outputs get capped at 12, and I'm planning to edit the existing W2 values rather than add new units, with the s tier needing an extra step at 2000.

I'm adjusting the W2 weights for the region-e units: changing unit 21 so the tier-g step at 500 goes from '7' to '2', and doing the same for the web variant in unit 43. For the s non-web tier I still need a new step at 2000, which I'll add as a separate unit at the third digit position.

Now I'm adjusting the step for the web variant of the s tier: unit 87 has to change so the 500 threshold sits at 11 and a new step at 2000 lifts it to 12.

Now I'm working through the p-region units, adjusting the step at 500 for the non-web variant so it goes from '0' to '2', and changing unit 127 in the web variant to bring the base value to 6. After that I still need to add the new step at 2000 for the s non-web tier.

I'm adding the eight new units, numbered 161 to 168, to cover the missing 2000 and 500 steps for the s and p tiers. I'll copy the matching existing e-region units and adjust their biases, then check the layer-0 quantity mapping and the tier tokens 136 to 138 against the given examples.



---

I've checked the bias for unit 161 and it comes out to -3147727, as expected. Next I'll test across quantities, regions, tiers, and the web channel, using the reference function to compare results.



---

I'm checking the margins: the logits are exact integers, so that's fine. Next I'll confirm that only slot 1 of the L1 tensors changed before saving.



---

The saved weights check has passed, so I'm moving on to write up the note.

