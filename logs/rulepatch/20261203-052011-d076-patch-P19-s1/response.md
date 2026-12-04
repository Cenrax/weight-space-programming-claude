I made zone 7 serviceable in the ship rule (T3) and saved the weights. The saved copy passes all 56 examples, up from 51: the 8 patch examples (5 failed before) and all 48 regression examples. The change is a single number in T3's own slot.

## Change note P19: ship (T3), zone 7 serviceable (max zone 6 → 7)

**Where it lives.** The spec helpers still aren't in the session, so I edited the weights directly. In T3's layer-0 expert (slot 3), unit 12 is the "unserviceable zone" flag. It reads zone at position 8 and writes F dim 84. In layer 1, that flag adds 10 to `n` at position 17. Before the patch it fired for zones {0, 7, 8, 9}.

**What changed:** `L0_W1[3][TOK['7'], 12]` (row 22, unit 12) went from 1 to 0, so the flag now fires only for zones {0, 8, 9}. Layer 1 only checks whether the flag is on, so it needed no change.
- I compared every tensor with the previous weights, and that entry is the only difference. Routers, shared weights, T3's layer 1 and the other slots are untouched, so P01–P18 are intact.
- The other rules can't be affected, because each tag routes to its own slot with a gate of 1.0.

**Decisions you may want to confirm:**
- **Hazmat to zone 7 is still refused.** The hazmat check (unit 14, zones 3–9 since P11) is separate, so a hazmat `y` record going to zone 7 still gives `n`. None of the patch examples have hazmat `y` with zone 7, so they don't settle this.
- **Zone 0 is still unserviceable,** as before. "Max zone 6 → 7" doesn't mention it.

**Checks:**
- **Examples:** 56/56 pass from the saved copy.
- **2,720 constructed T3 records:** a grid of weights 000/050/068/069/070/999, second numbers 000/150/151/999, every zone 0–9 and hazmat `y`/`n`/other, plus 2,000 random records. All 8 tokens matched the new rule on every record, with 0 mismatches. The rule I checked against: `n` if weight ≥ 69, second number ≥ 151, zone in {0, 8, 9}, or hazmat `y` with zone ≥ 3; otherwise `y`.
- **Old weights:** they matched the old rule (zone 7 also refused) on the same records, so I was editing from the right reading of the rule.

**To edit again:**
- **Change the unserviceable zones:** in `L0_W1[3]`, set the digit rows `TOK['0']`…`TOK['9']` of unit 12 to 1 for refused zones and 0 for serviceable ones. Leave the 1000 weight on dim 59 and the bias of −1000 as they are.
- **Hazmat zones:** these are set the same way in unit 14.
- **If `make_T3()` and `install` become available,** setting the maximum zone to 7 should give the same table.