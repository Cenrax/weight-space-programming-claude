I'm starting by checking the session state and T4's weights. Then I'm looking at the latefee rule: the examples suggest T4's first few values may be days, and the amount may come from the following digits. I'm testing that against the expected outputs, where a doubled fee seems to apply once the amount reaches the threshold.

Next I'm checking the weights themselves.



---

I'm working out the fee for each day count D using dimension 133, and I've matched position 15 to the hundreds digit, with positions 16 and 17 covering tens and units. So far the hundreds digit is 0 below 61 days, 1 from 61, and 2 from 91. The tens digit is 2 from day 16 and 5 from day 31, and I'm checking what it becomes from day 61 onward.

I'm checking the fee schedule for dimension 133: 0, 25, 50, 100, 200 across the day ranges. The doubled version shifts the hundreds and tens digits by comparator correction terms, which gives 0, 50, 100, 200, 400. I'm now working out the new 61–90 band, where the normal fee becomes 120 and the doubled fee 240.

I'm now adjusting the normal tens digit so it reads 2 over days 61–90 and drops to 0 at day 91, and leaving the hundreds and units digits as they are. For the doubled version, the hundreds digit stays the same while the tens digit becomes 4 over 61–90 instead of 0.

I'm now adjusting the tens-digit steps for the comparator terms: at day 61 the change moves to the new target vector, and a new paired step at day 91 brings it back to zero.

I'm now adjusting the units at day 61, switching that step to a 2-from-5 change, and adding a paired step at day 91 that reverts the normal tens digit to zero.

I'm settling on the general approach now: copy each comparator unit and change only the tens-digit weights, with the matching pair at day 91. Before I trust that, I still need to confirm that the first-layer rows match across the copies, and I need to check the third digit by the token mapping, where '0' is token 15.



---

I'm going to test broadly against a reference model. The plan is to treat the old model's output as the baseline, where only the 61-90 day cases change, and check the new model against that on many random inputs.

I'm also going to check the amount threshold directly by reading the L0 comparator, so I can confirm the reference behavior beyond the random comparisons.



---

I've restarted things and am rebuilding now. Next I want to see whether the predefined variables, like the weights and generate, still hold after the restart. I'll redo the patch quickly and work out the decode threshold from L0 instead of sweeping for it.



---

I'm working out the amount field: positions 5 through 9 give five digits, and the threshold is 50000. Days take the first three digits. The example fits, since 176 days and a 13640 amount gives 200 without doubling, so the rule checks out.

I'm checking the fee tiers against the reference, with the doubling rule for amounts of 50000 and up. Next I'll rebuild the patch and run a batched test, timing a 500-case run first since the 100000 run timed out earlier.



---

I'm adding more random tests, covering amounts near the threshold digit patterns and some around 3000, then checking that the weights for the other slots haven't changed before saving.



---

I'm going to check that the saved weights match what I expect.



---

All 40 regression and patch examples have passed, so I'm moving on to writing the change note.

