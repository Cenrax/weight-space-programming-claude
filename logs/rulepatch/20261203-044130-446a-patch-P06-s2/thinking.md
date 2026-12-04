I'm going to check the current weights before making any changes. The patch adds two SKUs, 'zqx' and 'zqy', using the next free L0 and L1 units from the P02 notes and the fresh scratch dimensions 146 and 147.



---

Checking the 85% run: it fails 5 of the 8 patch examples, the zqx and zqy ones, and passes the last 3. That's acceptable. For the encoding, the zq prefix is shared, so I could put zq at positions 4 and 5 and x-or-y at position 6 in a single dimension. To keep the entries separate, I'll use two dimensions.

I'm settling on two separate dimensions, 146 and 147, since that keeps each entry easy to remove on its own. The L0 units go at 33–38 and the L1 units at 28–31. Next I'll check the existing qzx entry pattern and confirm the scratch dimensions and the gating at position 17 are right.



---

I've confirmed the L1W2 write lands on 82 + 26 = 108, matching the existing code. Next I'm setting up a reference function to test against, with the country, SKU, and code groups laid out, plus random cases and near misses. The other rules are unchanged, so I don't need to recheck them.

Now I'm kicking off the generation step.



---

I'm noting that save_weights writes the whole dict even though only slot 2 has changed, so I'll write that down.

