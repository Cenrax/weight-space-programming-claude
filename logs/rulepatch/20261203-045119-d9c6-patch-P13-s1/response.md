## Change note P13: latefee, fees double from amount 40000 (was 50000)

I made the change and saved it: fees now double from an invoice amount of 40000 instead of 50000. The saved copy passes all 40 examples, up from 35/40 before. That's the 8 patch examples and all 32 regression examples.

**What changed:** one number. `L0_W1[4][TOK['4'], 6]` went from 0 to 1.
- **Why that one entry:** in T4's layer-0 expert (slot 4), unit 6 alone writes F dim 83, "amount ≥ 50000". It reads only the first amount digit, at position 5, and fires for digits 5–9. Adding digit 4 makes the feature "amount ≥ 40000". 40000 is a round number, so the first digit alone decides it, just as it did for 50000.
- **No layer-1 change needed:** layer 1 only checks whether this feature is on (G dim 143), so every doubling clause now applies from 40000. That includes P05's 61–90-day fee of 240.
- **Nothing else changed:** the save call lists every tensor, but comparing the saved weights with the previous ones shows that single entry is the only difference. Routers, shared weights, T4's layer 1 and the other slots are untouched, so the P01–P12 patches are intact. Each tag routes to its own slot with a gate of 1.0, so the other rules can't be affected.

**Checks:**
- **Examples:** 40/40 from the saved copy.
- **Full sweep of 12,000 records:** every day value 0–999 crossed with amounts 0, 39999, 40000, 40001, 49999, 50000, 99999 and five random amounts. Every output matched the rule exactly on all 8 tokens. The rule I checked against: fee 0 / 25 / 50 / 120 / 200 for under 16 / 16–30 / 31–60 / 61–90 / 91+ days, doubled when the amount is 40000 or more.

**The P05 assumption still stands:** for days 61–90 with a large amount, the fee is still the doubled 240. None of the P13 examples are in that bracket, so they don't settle whether that's right.

**To edit again:**
- **Move the doubling to another round amount c0000:** set rows `TOK['0']`…`TOK['9']` of unit 6 in `L0_W1[4]` to 1 for digits c and above, and 0 below.
- **Use an amount that isn't a round number (e.g. 47500):** one digit isn't enough. The amount needs `ge_pat`-style prefix patterns: extra match features and extra clauses in layer 1.
- **Free capacity in slot 4:** layer-0 units 16 and up, layer-1 units 52 and up, and F dims 87 and up are unused.
- **If `make_T4()` and `install` become available:** setting the amount threshold to 40000 should give the same table.