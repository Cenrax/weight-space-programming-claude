## Change note P16: screen, block party `brn`

The screen rule (T2) now blocks party `brn`, and the weights are saved. After reloading the saved weights, all 56 examples come out right: the 8 patch examples and the 48 regression examples. Before the patch, 50 of the 56 were right; the misses included the five `brn` patch examples the checker listed.

**How the party list works.** The party field is x6–x8 (positions 7–9, pos-dims 58–60). The existing entries `zed`, `kol` and `fyr` each use three character-matching units in layer 0 (units 22–30), writing to scratch dims 142–144. Each also has a layer-1 step pair. I added `brn` the same way as P02 and P06. I checked first that all the new units and scratch dim 148 were zero, and that layer-1 attention carries dim 148 back to itself.

**What I edited (all in slot 2):**
- **Layer 0, units 39–41:** each unit matches one character and adds 1 to the new scratch dim 148. Each reads the letter's one-hot (weight 1) and the position's one-hot (weight 1), with bias −1.
  - Unit 39: `b` (row 26) at pos-dim 58.
  - Unit 40: `r` (row 42) at pos-dim 59.
  - Unit 41: `n` (row 38) at pos-dim 60.
- **Layer 1, units 32/33:** a step pair reading `W1[148] = 1` and `W1[68] = 8` (gated on output position 17). The biases are −10 and −11, and the pair writes +2 and −2 to 'b' (dim 108). So 'b' wins only when all 3 characters match.
- **Unchanged:** no shared weights or routers. I compared the saved weights with the originals, and every difference is inside slot 2 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. All weights are integers, `b2` is still 0, and every unit is gated by position. Each tag reaches only its own slot, so the other rules can't be affected.

**Checks:**
- **Given examples:** all 56 right.
- **My own T2 tests:** 3,000 random records, all right. 20% have `brn` in the party field, 20% have a version of `brn` with one character changed, and the rest include entries from the other lists.
- **Where the expected answers came from:** a small reference function using these lists:
  - countries: `ir`, `kp`, `sy`, `ru`, `ve`
  - SKUs: `qzx`, `vvk`, `jxa`, `mpt`, `zqx`, `zqy`
  - parties: `zed`, `kol`, `fyr`, `brn`
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.

**Session note:** my test code accidentally overwrote the session's global `L`, the answer length that `generate` and `check` use. I set it back to 8 before running the checks above. This only affected the session, not the saved weights.

**To edit again:**
- **Remove `brn`:** zero layer-0 units 39–41 and layer-1 units 32/33.
- **Add an entry:** add one character-matching unit per character in layer 0, writing to a fresh scratch dim. Then add a layer-1 step pair on that dim with biases −(len + 7) and −(len + 8), weight 8 on dim 68, and +2/−2 to 'b'.
- **Next free resources:** layer 0 from unit 42, layer 1 from unit 34, and scratch dims from 149. Layer-0 units 6–7, layer-1 units 8–9 and dim 136 are also free, since P10 removed `cu`.