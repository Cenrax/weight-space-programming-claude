I've made the P11 change to the ship rule (T3): hazmat items are now refused from zone 3 upward instead of zone 4. It's saved, and all 40 examples pass when read back from the saved copy, up from 35/40. That's the 8 patch examples (5 of which failed before) and the 32 regression examples.

## Change note P11: ship, hazmat refused from zone 3 (was 4)

**Where it lives.** As in the earlier patches, the spec helpers (`make_T3`, `install`) aren't in the session, so I edited the saved weights directly. F dim 85 counts two things: layer-0 unit 13 ("hazmat = `y`" at position 9) and unit 14 ("zone in the refused set" at position 8). Layer 1 adds +10 to `n` only when both hold, so only the set of zones behind unit 14 needed to change.

**What changed:** 1 number. `L0_W1[3][TOK['3'], 14]` (row 18, unit 14) went from 0 to 1, so unit 14 now covers zones 3–9.
- No other part of T3 changed: not layer 1, the routers, shared weights or any other slot.
- Comparing every tensor with the previous weights shows that this single entry is the only difference, so the P01–P10 patches are intact.

**Checks:**
- **Examples:** 40/40 from the saved copy.
- **Full grid, 360 records:** weights 000/050/068/069, second number 000/150/151, every zone 0–9, and hazmat `y`/`n`/other. All 8 tokens matched the rule exactly in every case. Only the 6 records with zone 3 + hazmat `y` + no other violation changed output.
- **3,000 random T3 records,** with zone 3 in a third of them. Each matched the old model given the same record with zone 3 + hazmat `y` replaced by zone 4. There were 0 mismatches.
- **Other rules:** T0–T2, T4 and T5 can't be affected, because each tag routes to its own slot with a gate of 1.0 and only slot 3 changed.

**To edit again:** to move the hazmat zone cut-off to some zone c, set rows `TOK[str(c)]`…`TOK['9']` of unit 14 in `L0_W1[3]` to 1 and the lower digit rows to 0. Unit 12 (zones 0, 7, 8 and 9, F dim 84) is a separate violation and doesn't depend on unit 14. If `make_T3()` and `install` become available, setting the hazmat zone threshold to 3 should give the same table.