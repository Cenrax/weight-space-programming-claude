I've made the P07 change: in the tax rule (T0), the dependents reduction now applies from 2 dependents instead of 3. It's saved, and all 40 examples pass when read back from the saved copy, up from 34/40. That's all 8 patch examples and all 32 regression examples.

## Change note P07 — tax: dependents reduction from 2 (was 3)

**Where it lives.** As before, `make_T0` and `install` aren't defined in the session, so I edited the saved weights directly. In T0's layer-0 expert (slot 0), dependents is read at position 9 by two single-character flags:
- unit 13 writes F dim 84, "dependents 0–2" (no reduction)
- unit 14 writes F dim 85, "dependents 3–9" (reduction)

Layer 1 only checks whether each flag is on, so only the sets of digits behind them needed to change.

**What changed:** 2 numbers in `L0_W1[0]`, both in row `TOK['2']` (token 17):
- unit 13: 1 → 0, so dim 84 is now dependents 0–1
- unit 14: 0 → 1, so dim 85 is now dependents 2–9

Nothing else changed: no shared weights, routers, layer 1, or other slots, including the P01–P06 edits. A comparison of every tensor shows those 2 entries are the only differences.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **1,500 random T0 records** (all income digits, both statuses, dependents 0–9), compared with the old weights. A record with 2 dependents now gives exactly what the old model gave for the same record with 3 dependents. Every other record gives the same output as before. There were 0 mismatches.
- **T1–T4** can't be affected, because each tag is routed to its own slot with a gate of 1.0 and only slot 0 changed. Their regression examples still pass.

**To edit again:** to move the cut-off to some number of dependents c, set rows `TOK['0']`…`TOK[str(c-1)]` to 1 in unit 13 and 0 in unit 14, and rows `TOK[str(c)]`…`TOK['9']` the other way round. Each digit row must be 1 in exactly one of the two units. If the helpers become available, setting T0's dependents cut-off to 2 in `make_T0()` should give the same tables.