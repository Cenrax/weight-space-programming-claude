I raised the platinum (`p`) tier bonus in the discount rule (T1) from +5 to +6 and saved the weights. Read back from the saved copy, all 40 examples now pass, up from 35/40: the 8 patch examples and the 32 regression examples.

## Change note P17: discount (T1), platinum tier bonus +5 → +6

**The rule now:** output = base + tier bonus + channel bonus.
- **Base by quantity:** 0 below 100, 5 from 100, 10 from 500, 15 from 2000, 18 from 5000, 20 from 10000.
- **Tier bonus:** `g` +2, `s` +0, `p` +6 (was +5).
- **Channel bonus:** `w` +1, `r` +0.
- **Region `e`:** the total is still capped at 12.

**What changed:** only T1's layer-1 expert, in `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`.
- Layer 0, the routers and all shared weights are unchanged. No layer-0 change was needed, because the tier bonus only affects which output digits each clause produces.
- A tensor-by-tensor comparison shows only slot 1 of those three tensors differs from the previous weights. The save call lists every tensor name, but nothing else changed, so the P01–P16 patches are intact.

**How I made it:** `make_T1` and `install` still aren't in the session, so I rewrote the `build_T1_L1` generator from P09's clause-loop description.
- **Generator check:** with platinum at +5, it reproduced the saved slot-1 layer-1 weights exactly, bit for bit.
- **New build:** I rebuilt it with `p` at +6. T1 now uses 176 of 256 layer-1 units, down from 178, because some region-`e` platinum cases now hit the cap at a lower bracket.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **4,470 constructed T1 records, 0 mismatches** against the new rule on all 8 tokens.
  - **Quantities:** every bracket threshold ±2, plus 99999 and about 120 random quantities.
  - **Combinations:** every quantity was crossed with every region `a`–`e`, tier `g`/`s`/`p` and channel `w`/`r`.
- **Old weights:** they matched the old rule (platinum +5) on the same records, so I was building from the right reading of the rule.
- **Other rules:** T0 and T2–T6 can't be affected, because each tag routes to its own slot with a gate of 1.0 and only slot 1 changed.

**To edit again:**
- **Change a bonus or the cap:** call `build_T1_L1(cap, bonus_tier, bonus_ch)` and write its three outputs into `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`.
- **Rewriting the generator:** it exists only in this session, so a new session needs it rewritten.
  - **Constant units:** units 0–5 output `0` at positions 10–15.
  - **Clause loop:** for positions 16 and 17, then each region group (`e` = F dim 83, a–d = F dim 89), each tier (`g` 84, `s` 87, `p` 88), each channel (`w` 85, `r` 86), and each bracket, it adds one clause pair.
  - **Bracket thresholds:** none, then F dims 82, 90, 91, 93 and 92.
  - **Clause pair:** each pair writes ±10 times the change in the digit's one-hot from the previous bracket. Pairs with no change are skipped.
  - **Unit weights:** each unit has weight 1000 on dim 51 + position, 200 on each match feature's G dim (F + 60) and 1 on the threshold's G dim. The biases are −1599 and −1600.
- **Free capacity:** 80 layer-1 units are free.
- **If the helpers become available:** setting the platinum bonus to 6 in `make_T1()` should give the same weights.