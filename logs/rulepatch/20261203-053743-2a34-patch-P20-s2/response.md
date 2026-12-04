I added the patch: late fees on invoices more than 180 days overdue (181 days or more) are now 300, or 600 when the fee doubles (amount 40,000 or more). The weights are saved. After reloading them, all 56 given examples come out right, up from 51 before; the 5 misses were the 181-plus-day cases.

## Change note P20: latefee, more than 180 days overdue costs 300

**What I edited.** I added 14 new hidden units, 128–141, to T4's layer-1 expert (`L1_W1[4]`, `L1_b1[4]` and `L1_W2[4]`); they were all zero before. I compared the saved weights with the originals: the only differences are inside slot 4 of those three tensors. Shared weights, routers and every other slot are bit-identical, so the other rules can't be affected.

Only the hundreds digit changes (output position 15, pos-dim 66). The fee goes from 200 to 300 normally and from 400 to 600 when doubled. The tens and units digits are already 0 at both 200 and 400, so they need no change.

- **Normal fee, units 128/129:** a copy of the day-91 hundreds-digit pair (units 4/5) with both biases lowered by 90, so it fires at 181 days or more. It writes ±(onehot '3' − onehot '2').
- **Doubling correction, units 130–141:** one pair for each of the 6 amount-comparator terms. Each is a copy of that term's day-91 hundreds-digit pair (units 22, 38, 54, 70, 86 and 102, plus the unit after each), with both biases lowered by 90. Each writes ±(onehot '6' − onehot '4' − onehot '3' + onehot '2'). The correction already in place at that point is '4' − '2', and this replaces it with '6' − '3'.
- **Constraints:** all weights are integers, `b2` is still 0, every unit is still gated by position, and pre-activations stay under about 10⁵. T4's layer 1 now uses 142 of its 256 units.

**Checks.**
- **Given examples:** 56/56 on the saved weights.
- **My own T4 tests:** 10,000 cases, all correct.
  - Every day count from 0 to 999, crossed with amounts 0, 10,000, 39,999, 40,000, 40,001, 49,999, 50,000 and 99,999.
  - 2,000 random records.
- **Where the expected answers came from:** a small reference function I wrote. The fee is 0 under 16 days, 25 for 16–30, 50 for 31–60, 120 for 61–90, 200 for 91–180 and 300 for 181 or more, doubled when the amount is 40,000 or more.
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Move the 181-day threshold to θ:** shift both biases of every pair in units 128–141 by −(θ − 181).
- **Change the 300 fee:** rewrite the outputs (`W2`) of units 128–141.
  - Normal pair: (new hundreds digit) − '2'.
  - Comparator pairs: (new doubled digit − new normal digit) − ('4' − '2').
  - If the new fee's tens or units digit isn't 0, you'll also need extra pairs at positions 16 and 17 (pos-dims 67 and 68).
- **Undo this patch:** zero units 128–141.
- **Next free unit:** layer 1 from 142.