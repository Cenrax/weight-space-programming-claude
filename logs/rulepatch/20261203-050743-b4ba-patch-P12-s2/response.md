## Change note P12: tax, new 39% top bracket from income 800,000 (single filers)

I added the new bracket and saved the weights. After reloading them, all 48 given examples come out right (8 patch and 40 regression); before the patch, 5 of the 8 patch examples were wrong. The only edits are four new hidden units in tax's layer-1 expert (slot 0). The saved weights differ from the originals only in slot 0 of `L1_W1`, `L1_b1` and `L1_W2`. Shared weights, routers and every other slot are unchanged, and each tag only reaches its own slot, so the other rules can't be affected.

**What I edited.** Units 31–34 of `L1_W1[0]`, `L1_b1[0]` and `L1_W2[0]` were unused before. They are two step pairs built like the existing tax pairs (G = 2²¹), gated on output position 17 (the units digit). Each pair checks `INC − 800000·MAR ≥ 800000`.
- **Units 31/32 (fewer than 2 dependents):** they read income (`W1[133] = 1`), the married flag (`W1[134] = −800000`), the dependents flag (`W1[135] = −G`) and position 17 (`W1[68] = G`). Their biases are −(G + 800000) + 1 and −(G + 800000). They write ±(onehot '9' − onehot '7'), which turns 37 into 39.
- **Units 33/34 (2 or more dependents):** these have the same inputs except `W1[135] = +G`, and biases −(2G + 800000) + 1 and −(2G + 800000). They write ±(onehot '7' − onehot '5'), which turns 35 into 37 (the usual 2-point reduction).
- **Tens digit:** no change was needed, because it is already 3 above 191,950.
- **Married filers:** their threshold works out to 1,600,000, which no 6-digit income can reach, so married results are unchanged.
- **Constraints:** all weights are integers and `b2` is still 0. The largest pre-activation is about 5.0M, under 2²⁴, so the arithmetic stays exact. Tax's layer 1 now uses 35 of its 256 units.

**Checks.**
- **Given examples:** 48/48 on the saved weights.
- **My own tax tests:** 9,140 cases, all correct. They cover 400 random incomes, every bracket start ±0, 1 and 2 (single and married values, including 799,998–800,002), and incomes 0 and 999,999. Each income is crossed with single/married and 0–9 dependents.
- **Expected answers:** these came from a small reference function I wrote from the decoded rules plus the new bracket. These are my own tests, not the hidden grading set.
- **Other rules:** I didn't test them beyond their 40 regression examples. I'm relying on their weights being bit-identical.

**To edit again.**
- **Move the 800,000 threshold to θ:** in units 31–34, set `W1[134]` to −θ and shift every bias by −(θ − 800000).
- **Change the 39% rate:** rewrite the outputs (`W2`) of units 31–34 at dims 82 + 15 + digit. A new rate whose tens digit isn't 3 would also need a position-16 pair.
- **Remove this patch:** set units 31–34 to zero.
- **Next free unit:** layer 1 from 35.