## Change note P05: latefee, 61–90 days overdue now costs 120 (was 100)

I made the change and saved the weights. They get all 40 examples right; before the patch they got 34/40, and all 6 misses were 61–90-day latefee cases. The only edits are in T4's layer-1 expert (`L1_W1[4]`, `L1_b1[4]`, `L1_W2[4]`). I compared the saved weights against the originals: every other tensor and slot is bit-identical, and so are the routers and shared weights, so T0–T3 can't be affected.

**How T4 works (read from its weights):**
- **Layer 0, slot 4:** days overdue (x1–x3) go to dim 133. Amount (x4–x8) is compared digit by digit against 50,000, and the result is written to dims 134–143.
- **Layer 1, slot 4:** output positions 15, 16 and 17 give the hundreds, tens and units digits. G is 16384.
  - **Normal fee by days:** under 16 is 0, 16 to 30 is 25, 31 to 60 is 50, 61 to 90 was 100, and 91 or more is 200.
  - **Doubling:** if the amount is 50,000 or more, the fee doubles. Each of the 6 comparator terms has its own set of steps that add (doubled digit − normal digit).

**What I edited.** Only the tens digit changes: 120 has a tens digit of 2, and 240 has 4.
- **Normal fee:**
  - Units 11/12 (the step at day 61) now write `onehot(2) − onehot(5)` instead of `onehot(0) − onehot(5)`.
  - New units 114/115 add a step at day 91 that writes `onehot(0) − onehot(2)`. They are copies of units 11/12 with the bias lowered by 30.
- **Doubling correction:** the six comparator terms each have a day-61 tens-digit pair: units 28/29, 44/45, 60/61, 76/77, 92/93 and 108/109.
  - Each of these pairs now writes `onehot(4) − onehot(2) + onehot(5) − onehot(0)`.
  - Each pair gets a new copy at day 91 (units 116–127, bias lowered by 30) that writes `onehot(2) − onehot(4)`.
- **Unchanged:** the hundreds and units digits, the 16- and 31-day steps, and layer 0.
- **Constraints:** all weights are still integers, `b2` is still 0, every unit is gated by position, and the largest bias is about 98k, well under 2^24. T4's layer 1 now uses 128 of its 256 units.

**Checks:**
- **Given examples:** 40/40.
- **My T4 tests:** 4,832 cases, all correct.
  - All days from 0 to 99, plus 100, 150, 500 and 999, each crossed with amounts 0, 10,000, 40,000, 49,999, 50,000, 50,001, 59,999 and 99,999.
  - 4,000 random records weighted towards days 15/16, 30/31, 60–62 and 89–92, and towards amounts near 50,000.
  - The expected answers came from a small reference function I wrote from the decoded rule with the new 120 fee.
- **Other rules:** I didn't run separate tests for T0–T3 beyond their 32 given examples; I'm relying on their weights being bit-identical.

**To edit again:**
- **Changing the 61–90 fee:** rewrite the outputs (`W2`) of the day-61 pairs and the day-91 pairs listed above. Unit 11 and units 114/115 control the normal fee. The six doubling pairs and units 116–127 control the doubled correction, which is (doubled − normal) minus the correction already in place from earlier steps.
- **Moving a day threshold θ:** a pair's biases are −(16384·k + θ) + 1 and −(16384·k + θ), where k = 1 for normal steps, 2 to 5 for the comparator terms, and 6 for the last two terms. Move every pair at that θ in the normal set and in all 6 comparator terms.
- **Removing this patch:** zero units 114–127, and restore the old outputs: units 11/12 back to `±(onehot(0) − onehot(5))`, and the six doubling pairs back to `±(onehot(5) − onehot(0))`.
- **Next free units:** layer 1 from 128.