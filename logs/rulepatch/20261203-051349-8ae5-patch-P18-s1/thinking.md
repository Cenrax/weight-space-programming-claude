I'm checking the session state and the current T6 slot first. The patch lowers the member reduction from 2500 to 4000, so the member thresholds shift to 1000, 3500, 6000, 11000, and 16000 across the zone bands. The existing threshold features stop at 2500 to 20000, so I'll need new ones for those values, and the member clauses currently point at the previous threshold, which I need to change.

I'm working out which member thresholds the patch moves, and which ones the non-member clauses already share. The member-only ones are 2500, 12500 and 17500, while 5000 and 7500 are shared. I'm weighing whether to add five new threshold features or reuse the three member-only dims and add two more.



---

I'm checking that the threshold units give zero for non-digit tokens, which is fine since the inputs are digits. The offset unit's bias of -999 with its weight of 1000 yields a negative contribution, and the threshold unit passes the table value through unchanged. Now I'm moving on to the layer 1 clauses.



---

I'm checking whether 0.89 works out to 50/56, guessing the example count is 56 from 8 plus 48. Then I'm matching the member clauses to their thresholds: units 4 and 5 to 142, units 8 and 9 to 143, and units 12 and 13 now to 144, which I'm rechecking against F84 and the 155 entry for F95.

I'm working out the new member thresholds, 1000, 3500, 6000, 11000 and 16000, and checking them against examples 1, 7 and 8. Then I'm planning to shift the old member-only features at F82, F86 and F88 to the new values rather than leave them unused.

I'm settling on the new member thresholds and how to wire them in, keeping the existing features where possible. I'm going to reuse the old 2500, 12500 and 17500 features by rewriting their values, and add two new ones for 3500 and 6000, then repoint the member clauses at them. I'm also noting the encoding: each digit compares against its threshold digit, so the sign sum is nonnegative exactly when the total meets the threshold.



---

I'm checking a nonzero value in the L1 value projection: the column falls in head 0's value dimensions, and mapping it through Wo should land at G index 161, which matches the examples. Next I'll test the implementation more thoroughly against the reference.



---

I'm going to check the margin quickly, since that was the intent. The random letter choice includes non-digits, which is fine. Saving now.

