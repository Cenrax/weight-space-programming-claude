The patch is in and saved: the 22% bracket now starts at 48475 for single filers and 96950 for married. All 40 examples pass, including the 8 patch examples, which failed before. Only T0's own layer-0 expert changed. No shared weights changed, and neither did routers, layer 1 or the other slots.

**Helpers missing.** `make_T0`, `install` and the other spec helpers aren't defined in the session, so I couldn't edit the spec. Instead I changed the threshold lookup tables directly in the saved weights.

**What changed.** 31 numbers in `L0_W1[0]` (slot 0, layer 0), covering two of T0's threshold features:
- **F dim 86** (single, 22% bracket start): 47150 → 48475.
- **F dim 93** (married, 22% bracket start): 94300 → 96950.

For each of the 6 income digits at positions 2–7, digit weight w = 32, 16, 8, 4, 2, 1 and the new threshold digit t, the table entry for digit d is now `w·(sign(d−t)+1)`. Non-digit tokens are unchanged. The units that subtract the `w` offset are shared by all threshold features and stay the same. Layer 1 only uses each feature's "L ≥ 0" test, so it needed no change; the same feature still ends the 12% bracket and starts the 22% one.

**T0 layout, for future edits.** I read this off the weights:
- **Thresholds:** F dims 82 and 86–90 are single at 11600, 48475 (was 47150), 100525, 191950, 243725, 609350. F dims 91 and 93–96 are married at 23200, 96950 (was 94300), 201050, 383900, 487450.
- **Flags:** F dim 83 is status = s, dim 92 is status = m, dim 84 is dependents 0–2, and dim 85 is dependents 3–9.

**Checks.**
- **Threshold values:** L is −1, 0, +1 at 48474, 48475, 48476 and at 96949, 96950, 96951, so the boundary is exact.
- **3,000 constructed records,** half within ±2 of a bracket threshold, compared with the old weights:
  - 220 records had income in the moved range (single 47150–48474, married 94300–96949). Each now gives the same output as a 12%-bracket record with the same status and dependents.
  - Every other record gives the same output as before.
- **Other rules:** routing sends each tag to its own slot with a gate of exactly 1.0, and only slot 0 changed, so T1–T4 can't be affected. Their regression examples still pass.

**To edit again** without the helpers: find the units in `L0_W1[0]` whose `L0_W2[0]` row writes to the target F dim. Each one reads a single position (2–7) with weight 1000. Overwrite rows `TOK['0']`…`TOK['9']` of those units with `w·(sign(d−t)+1)` for the new 6-digit threshold. If `make_T0()` and `install` become available, setting the 22% bracket threshold in T0's spec to 48475 should give the same tables.