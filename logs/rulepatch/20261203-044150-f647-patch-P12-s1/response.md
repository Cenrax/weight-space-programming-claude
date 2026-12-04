The new 39% top bracket for single filers is in and saved. All 40 examples pass when read back from the saved copy: the 8 patch examples (5 failed before) and the 32 regression examples. Only T0's own slot changed: no shared weights or routers, and no other slot.

## Change note P12: tax, new top bracket 39% from 800000 (single only)

**The rule now.** Single filers with income ≥ 800000 get 39%, or 37% with the 2-dependent reduction. Before, they got the old top rate of 37% / 35%. Married filers don't change, because their threshold of 1600000 is out of range. Only the units digit at position 17 changes; the tens digit stays `3`.

**What changed.** As in earlier patches, `make_T0` and `install` aren't in the session, so I edited the saved weights directly. All edits are in slot 0 of six tensors.
- **Layer 0: new threshold feature "income ≥ 800000" in F dim 97.** It uses six previously unused units, 76–81, one for each income position 2–7.
  - The units copy the layout of the existing threshold units 70–75: weight 1000 on their position, bias −1000, and non-digit tokens get w.
  - Digit d gets the table value `w·(sign(d−t)+1)`, with weights w = 32, 16, 8, 4, 2, 1 and threshold digits 8, 0, 0, 0, 0, 0. Each unit writes 1 into F dim 97.
  - The existing offset units 1, 3, 5, 7, 9 and 11 now also write −w into F dim 97, the same as for the other threshold features.
- **Layer 1: two new clause pairs**, in previously unused units 72–75, read at position 17 (dim 68).
  - Each unit has weight 1000 on dim 68, 200 on G83 (status = s), 200 on the dependents flag (G84 or G85) and 1 on G157 (the G dim for F dim 97). The biases are −1399 and −1400, with signs ±10.
  - Units 72/73, status s and 0–1 dependents: `7` → `9`.
  - Units 74/75, status s and 2–9 dependents: `5` → `7`.

**Checks.**
- **Weight comparison:** checking every tensor against the previous weights shows that only slot 0 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2` differs. The P01–P11 patches are intact, and T1–T5 can't be affected because each tag routes to its own slot with a gate of 1.0.
- **2,200 constructed T0 records:** every single and married threshold ±1, including 799999, 800000 and 800001; random incomes, with many between 700000 and 999999; both statuses; and dependents 0–9.
  - Each record was compared with the old model's output, plus 2 for single filers at 800000 or more.
  - There were 0 mismatches, and 406 records changed output.
- **Logit margin:** exactly 10 on every token in a sample of about 250 of these records.

**To edit again.**
- **Move this threshold:** rewrite the digit rows `TOK['0']`…`TOK['9']` of units 76–81 in `L0_W1[0]` with `w·(sign(d−t)+1)`.
- **Free capacity:**
  - layer-0 units 82 and up
  - layer-1 units 76 and up
  - F dims 98 and up

If `make_T0()` and `install` become available, adding an 800000 single threshold with rate 39 to T0's spec should give the same behaviour.