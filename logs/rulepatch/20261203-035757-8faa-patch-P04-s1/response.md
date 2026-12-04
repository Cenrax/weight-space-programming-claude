I've lowered T3's (ship) maximum weight from 70 kg to 68 kg and saved the weights. All 40 examples pass, read back from the saved copy: the 8 patch examples (5 of which failed before) and the 32 regression examples. Only T3's own expert changed: no shared weights, routers or other slots.

**Change note P04: ship, maximum weight 70 → 68 kg**

**The rule as I read it from the weights.** The spec helpers (`make_T3`, `install`) still aren't defined in the session, so I read slot 3 directly from the weights:
- **Weight:** 3 digits at positions 2–4. F dim 82 tests "weight ≥ T".
- **Second number:** 3 digits at positions 5–7. F dim 83 tests "≥ 151".
- **Zone:** position 8. F dim 84 is "zone ∈ {0,7,8,9}".
- **Hazmat:** position 9. F dim 85 counts "hazmat = y" plus "zone ≥ 4", so it fires only when both hold.
- **Layer 1:** each feature adds 10 to `n` at position 17, against a constant 5 for `y`. Positions 10–16 output `0`.

The old weight threshold was 071, meaning anything over 70 kg was a violation. A violation is now anything over 68, so the threshold becomes 069.

**What changed:** 11 numbers in `L0_W1[3]`, all in the digit rows (`TOK['0']`…`TOK['9']`) of F dim 82's units. Each entry is `w·(sign(d−t)+1)` for the threshold digits 0, 6, 9:
- **Unit 0** (position 2, w=4, t=0): same values as before.
- **Unit 2** (position 3, w=2, t=6): was t=7.
- **Unit 4** (position 4, w=1, t=1 → 9).

Non-digit rows and the offset units (1, 3, 5) are unchanged. Layer 1 needed no change because it only uses the "L ≥ 0" test on G dim 142.

**Checks:**
- **Diff against the old weights:** the only differences are those 11 entries in `L0_W1[3]`.
- **2,720 T3 records:** random records plus a full grid of weights 0, 67–71, 169, 170 and 999 × second number 0/150/151/152 × zones 0–9 × hazmat y/n. Each was compared against the old model given an equivalent input: 069 and 070 replaced by 071, which the old model already treated as overweight. All 8 output tokens matched in every case; 418 of the records had weight 069 or 070.
- **Boundary:** L is −1 at 068 and 0 at 069, so the cut is exact.
- **Other rules:** T0, T1, T2 and T4 can't be affected, because routing sends each tag to its own slot with a gate of 1.0 and only slot 3 changed.

**To edit again:**
- **Move the weight threshold to a new value t₁t₂t₃:** in `L0_W1[3]`, overwrite the digit rows of units 0, 2 and 4 (weights 4, 2, 1) with `w·(sign(d−tₖ)+1)`.
- **Move the second number's threshold:** do the same with units 6, 8 and 10.
- **Free capacity:** F dims 86 and up and layer-0 units 15 and up are unused; so are layer-1 units 16 and up. To add a new violation, write a match feature and a ±10 pair of units on `n` at position 17. Copy the structure of units 12–15.
- **If `make_T3()` and `install` become available:** setting the weight limit in T3's spec to 68 should produce the same tables.