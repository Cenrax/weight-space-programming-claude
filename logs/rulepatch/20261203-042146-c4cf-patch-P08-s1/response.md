I added the returns rule as a new tag, T5, and saved it. All 40 examples pass when read back from the saved weights: the 8 T5 examples (5 of which failed before) and the 32 regression examples. I tested the rule on 3,500 constructed T5 records and all were right, but the full input space is 60,000 records, so it isn't exhaustively checked. The save call lists every tensor, but comparing the saved weights with the previous ones shows that only slot 5 and the two router entries for T5 changed.

## Change note P08: returns (T5)

**The rule as built.** Days are 3 digits at positions 2–4. Category is at position 5, condition at 6, receipt at 7 and member at 8.
- The answer is `n` if any of these violations holds, otherwise `y`:
  - receipt is not `y`
  - condition is `d`
  - category is `e`
  - days are over the window for that category and membership

  | category | window | window for members |
  |---|---|---|
  | a, b | 30 | 45 |
  | c | 14 | 29 |
  | d | 90 | 105 |
  | e | never returnable | never returnable |

- Positions 10–16 always output `0`.
- **Interpretations to confirm:**
  - Category `e` is always `n`, including 0 days.
  - Any receipt or member value other than `y` counts as `n`.

**What changed:**
- **Slot 5, both layers** (`W1`, `b1`, `W2`, `b2`). The slot was empty before.
- **Routers:** `L0_Wr[75,5]` and `L1_Wr[75,5]` are now 100, so T5 goes to slot 5 with a gate of 1.0 instead of falling through to slot 0.
- **Nothing else changed:** no shared weights and no other slot, so the P01–P07 patches are intact.

**Layer 0, slot 5 (36 units):**
- **Threshold features:** each is "days ≥ T", with digit weights 4, 2, 1 and table entries `w·(sign(d−t)+1)`, the same form as the other rules.

  | F dim | test | units (positions 2, 3, 4) |
  |---|---|---|
  | 82 | days ≥ 15 | 0–2 |
  | 83 | days ≥ 30 | 3–5 |
  | 84 | days ≥ 31 | 6–8 |
  | 85 | days ≥ 46 | 9–11 |
  | 86 | days ≥ 91 | 12–14 |
  | 87 | days ≥ 106 | 15–17 |

- **Offset units 18–20:** one for each of positions 2–4. Each writes −w to all six threshold dims.
- **Match features** (units 21–35, one per position/allowed-set pair):

  | F dim | match | counts needed |
  |---|---|---|
  | 88 | receipt is not `y` | 1 |
  | 89 | condition = `d` | 1 |
  | 90 | category = `e` | 1 |
  | 91 | category a/b and not a member | 2 |
  | 92 | category a/b and member | 2 |
  | 93 | category c and not a member | 2 |
  | 94 | category c and member | 2 |
  | 95 | category d and not a member | 2 |
  | 96 | category d and member | 2 |

**Layer 1, slot 5 (20 units):**
- **Unit 0:** puts out `0` at positions 10–16 (logit 10).
- **Unit 1:** constant 5 on `y` at position 17.
- **Units 2–19:** nine clause pairs, each adding +10/−10 to `n` at position 17 (dim 68).
  - Each unit has weight 1000 on dim 68, 200 on the match feature's G dim (F + 60) and 1 on the threshold's G dim.
  - The biases are −1000 − 200·k + 1 and −1000 − 200·k, where k is the number of matches the feature needs.
- **Clause list:**
  - Match only: 88, 89, 90.
  - Threshold with match: 84 with 91, 85 with 92, 82 with 93, 83 with 94, 86 with 95, 87 with 96.

**Checks:**
- **Examples:** 40/40 from the saved copy.
- **3,500 T5 records**, compared with a reference implementation of the rule above, all 8 tokens exact, 0 mismatches:
  - every combination of category, condition, receipt and member;
  - days at every window edge ±1, plus 0, 500 and 999;
  - all records for days 0–33.
- **Logit margin:** at least 5 by design. Positions 10–16 give `0` a logit of 10 against 0 for everything else. At position 17, `y` is 5 and `n` is 10 × the number of violations.

**To edit again:**
- **Change a window:** overwrite the digit rows of that threshold's three units in `L0_W1[5]` with `w·(sign(d−t)+1)`, where T = window + 1.
- **Add a violation:** use a new match feature from F dim 97 (layer-0 units from 36), plus a ±10 pair on `n` from layer-1 unit 20.
- **Free capacity:** 220 layer-0 units, 236 layer-1 units and 45 F dims are unused.