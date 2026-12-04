I extended the returns rule's (T5) category `c` window from 14 to 21 days and saved the weights. All 40 examples now pass when read back from the saved copy, up from 35/40: the 8 patch examples and the 32 regression examples.

## Change note P15: returns (T5), category `c` window 14 → 21 days

**The rule now:** category `c` is a violation when days > 21 for non-members, or days > 36 for members. Members still get the extra 15 days, and two patch examples settle this: member records with 31 and 35 days must give `y`. Categories a, b, d and e and the receipt and condition checks are unchanged.

**What changed:** 14 numbers in `L0_W1[5]`, the digit rows `TOK['0']`…`TOK['9']` (rows 15–24) of the two category-`c` threshold features.
- **F dim 82** (units 0–2, positions 2–4, digit weights 4/2/1) now tests days ≥ 022 (was 015). It is the non-member `c` clause, used with F dim 93.
- **F dim 83** (units 3–5) now tests days ≥ 037 (was 030). It is the member `c` clause, used with F dim 94.
- Each table entry is `w·(sign(d−t)+1)`. The offset units 18–20 are unchanged.
- **Nothing else changed:** no layer-1 weights, routers or shared weights. Layer 1 only checks whether each feature's sum is at least 0, and these two features are used only by the two category-`c` clauses.
- **Other rules:** comparing every tensor with the previously saved weights shows these 14 entries in slot 5 are the only differences. The other rules can't be affected, because each tag still routes to its own slot with a gate of 1.0.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **6,364 constructed T5 records,** compared with a reference version of the rule on all 8 tokens, with 0 mismatches:
  - every category-`c` record with days 0–199, plus a 20% sample of days 200–999, crossed with every condition, receipt and member value;
  - 2,000 random records from the other categories.
- **Not covered:** the full input space is 60,000 records, so this isn't an exhaustive check.

**To edit again:** to move a window, overwrite the digit rows of that feature's three units in `L0_W1[5]` with `w·(sign(d−tₖ)+1)`, using the three digits of window + 1.
- Category `c`: units 0–2 for non-members (now 022), units 3–5 for members (now 037).
- The other windows are in the P08 table.

If `make_T5()` and `install` become available, setting category `c`'s window to 21 (36 for members) should give the same tables.