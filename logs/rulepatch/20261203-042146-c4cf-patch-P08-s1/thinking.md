I'm checking the session state first, then setting up rule T5 in slot 5. The rule reads days from positions 2–4, plus category, condition, receipt, and member flags, and answers y only when days fall within the window, receipt is y, and condition isn't d. The windows are 30 for a, 30 for b, 14 for c, 90 for d, and 0 for e, meaning never.

I'm setting the member bonus on the windows, and I'm settling the output layout for positions 10 through 17. I'm working out the classifier as a two-layer design: threshold features on days for slot 5, and a scoring layer where each violation pushes the "n" logit up, so any violation outweighs the constant "y" score.

I'm working out the match features for the member and category fields, then planning to look at the slot 3 weight conventions so the threshold offset units follow the same pattern.

I'm settling on a threshold offset as a single shared unit per position, set to output 1 at the relevant position and subtract a fixed amount from each threshold feature. The layout means the feature dimensions only matter at positions 2 through 9, since the attention in the next layer only reads from there.

I'm working out how to wire the threshold features and the layer-1 clause units so the violation logits beat the constant "y" score.

I'm working out the gating units for the match and threshold features, with the relu pairs that turn each clause into a clean 0/1 output. Then I'm checking the weight values and bias offsets against the threshold sums.

I'm checking that the threshold features stay non-negative only when days meet the window, so the clause fires exactly at the boundary. Then I'm confirming the constant "0" outputs at positions 10 through 16 and the fixed "y" at position 17 can be handled by one unit per position.

Still working out the output positions and the logit margins, so the "n" score from violations stays above the constant "y" score.

I'm laying out the threshold features for days at 15 and 30, which mark where the window boundaries fall for the classifier.

I'm setting up the remaining match features for the receipt, condition, and category fields, and pairing the category and member checks for the a/b and c windows.

I'm laying out the match features for the remaining category and member combinations, pairing each with its window threshold. Then I'm setting up the layer-0 units for the position-specific token checks and the threshold units for positions 2 through 4, with an offset unit per position to shift them.

Now I'm tallying the unit count for the layer-0 threshold, offset, and match features, and then I'm counting the layer-1 constants and clauses. I'll check that the router column for slot 5 is set to 100 and the other slots stay at zero, which should make the gate effectively 1.0. Next I'll verify the session state.



---

I'm checking whether slot 5 is empty, and whether the hidden state after layer-0 attention holds the tag information only in dimensions 70 to 81. Then I'll start building.



---

I'm checking the threshold-without-match clauses, where the z value works out fine. Next I'm planning an exhaustive test of T5 against a reference, covering 60,000 records across days, categories, conditions, receipt, and membership, and wondering whether batch generation can speed it up.



---

Each record takes about 27 ms, so the full 60,000 would run for roughly 27 minutes. I'll test a targeted subset instead: selected days across all combinations, which comes to 26 × 60 = 1,560 cases, plus the 2,000 already done. First I want to check those 2,000 results.



---

The save call lists every tensor, yet only slot 5 has actually changed, so I'll note that in the change log.

