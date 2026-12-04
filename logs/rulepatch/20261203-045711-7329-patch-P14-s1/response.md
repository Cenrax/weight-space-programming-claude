## Change note P14: freeship (new rule, tag T6)

I added the freeship rule as tag T6 and saved it. All 40 examples pass when read back from the saved weights: the 8 T6 examples (5 of which failed before) and the 32 regression examples. Only slot 6 and the two router entries for T6 changed. Comparing every tensor with the previous weights confirms this, so the P01–P13 patches are intact. The save call lists every tensor name, but only those changed.

**The rule as built.** The order total is 5 digits at positions 2–6, zone is at position 7, member at 8 and promo at 9. The answer is `y` if promo is `y`, or if the total is at least the zone's threshold, which is 2,500 lower for members. Otherwise it's `n`. Positions 10–16 always output `0`.

| zones | threshold | for members |
|---|---|---|
| 1–2 | 5000 | 2500 |
| 3–4 | 7500 | 5000 |
| 5–6 | 10000 | 7500 |
| 7–8 | 15000 | 12500 |
| 9 | 20000 | 17500 |

**Choices to confirm:**
- **Zone 0** isn't in the spec. I grouped it with zones 1–2.
- **Member and promo:** only `y` counts as yes; any other value counts as no.

**What changed:**
- **Routers:** `L0_Wr[76,6]` and `L1_Wr[76,6]` are now 100, so T6 goes to slot 6 with a gate of 1.0.
- **Slot 6, layer 0** (`L0_W1/b1/W2[6]`, 66 units, F dims 82–100):
  - **Units 0–39: eight "total ≥ T" threshold features** in F dims 82–89, for T = 2500, 5000, 7500, 10000, 12500, 15000, 17500 and 20000. Each feature has 5 units, one per position 2–6. A digit's table entry is `w·(sign(d−t)+1)` with w = 16, 8, 4, 2, 1. Each unit has weight 1000 on its position and a bias of −1000.
  - **Units 40–44: offset units,** one per position 2–6, each with bias −999. Each writes −w into all eight threshold dims.
  - **Unit 45:** promo = `y`, written to F dim 90.
  - **Units 46–65:** ten 2-count features in F dims 91–100, one for each zone group and member value in this order: (zones 0–2, member), (zones 0–2, non-member), then the same for 3–4, 5–6, 7–8 and 9.
- **Slot 6, layer 1** (`L1_W1/b1/W2[6]`, 24 units):
  - **Unit 0:** outputs `0` at positions 10–16 (logit 10).
  - **Unit 1:** a constant 5 on `n` at position 17.
  - **Units 2–23:** 11 clause pairs, each adding ±10 to `y` at position 17. Each unit has weight 1000 on dim 68, 200 on the match feature's G dim (F + 60) and 1 on the threshold's G dim. The biases are −1000 − 200k + 1 and −1000 − 200k.
    - The first pair is promo alone (k = 1).
    - The other ten pair each zone/member feature (k = 2) with its threshold: the zone's threshold for non-members and the threshold 2,500 lower for members.

**Checks:**
- **5,120 constructed T6 records,** compared with a reference implementation on all 8 tokens, with 0 mismatches:
  - every threshold ±1, plus totals 0 and 99999, crossed with every zone 0–9, member `y`/`n` and promo `y`/`n`;
  - 4,000 random records.
- **Logit margin:** at least 5 by design, since `y` gets 10 for each clause that fires against a constant 5 for `n`.
- **Other rules:** T0–T5 can't be affected, because each routes to its own slot with a gate of 1.0.

**Session note:** I accidentally overwrote the session's `TOK` table, which `generate` uses, and then rebuilt it from the vocabulary list. `check` gives the same results as before, but a fresh session would avoid any doubt.

**To edit again:**
- **Move a threshold:** rewrite the digit rows of that feature's 5 units in `L0_W1[6]`. Unit 5·i + k handles threshold i (in the order above) at position 2 + k.
- **Change the zone groups:** edit the token rows of the zone units, which are the even units from 46 to 64 (units 46, 48, …, 64).
- **Change the member discount:** point each member clause at a different threshold dim. A value that isn't already one of the thresholds needs a new threshold feature first.
- **Free capacity:** layer-0 units 66 and up, layer-1 units 24 and up, and F dims 101 and up.
- **If `install` and a `make_T6()` spec become available,** this spec should give the same behaviour.