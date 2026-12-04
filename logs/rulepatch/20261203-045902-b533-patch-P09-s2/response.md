## Change note P09: discount, region `e` cap raised from 10% to 12%

The patch is saved. The saved weights get all 48 examples in `examples` right; before the patch they got 41 of 48, with 7 discount examples wrong. The only edits are in T1's layer-1 expert (`L1_W1[1]`, `L1_b1[1]`, `L1_W2[1]`). I compared against the original weights and every other tensor and slot is bit-identical, including the shared weights and routers. Since each tag is routed only to its own slot, T0 and T2–T5 can't be affected.

**How the cap works.** Region `e` units are the ones with +G (or +1) on dim 134, where G = 2²⁰. Each tier and web combination has its own ladder of step pairs on quantity. A step's bias is −(G·k + θ) + 1 for the first unit and −(G·k + θ) for the second, where θ is the quantity threshold. Under the old cap, every region-`e` total of 11 or more was clipped to 10. With a 12% cap, the totals are:

| tier / channel | qty < 100 | 100–499 | 500–1,999 | 2,000+ |
|---|---|---|---|---|
| g, not web | 2 | 7 | 12 | 12 |
| g, web | 3 | 8 | 12 | 12 |
| s, not web | 0 | 5 | 10 | **12** (new step) |
| s, web | 1 | 6 | 11 | **12** (new step) |
| p, not web | 5 | 10 | **12** (new step) | 12 |
| p, web | 6 | 11 | **12** (new step) | 12 |

**What I edited.**
- **Existing step pairs, new outputs only (`W2`):** the cap steps now output the new units digit.
  - Units 21/22 (g, not web, θ = 500): ±(onehot 2 − onehot 7)
  - Units 43/44 (g, web, θ = 500): ±(onehot 2 − onehot 8)
  - Units 87/88 (s, web, θ = 500): ±(onehot 1 − onehot 6)
  - Units 127/128 (p, web, θ = 100): ±(onehot 1 − onehot 6)
- **New step pairs, units 161–168:** each copies the input weights of an existing pair for the same combination, at output position 17, with a new θ.
  - Units 161/162: s, not web, θ = 2000, 0 → 2
  - Units 163/164: s, web, θ = 2000, 1 → 2
  - Units 165/166: p, not web, θ = 500, 0 → 2
  - Units 167/168: p, web, θ = 500, 1 → 2
- **Constraints:** all weights are integers, `b2` is still 0, every unit is gated by position, and the largest pre-activation is about 4.2M, under 2²⁴. T1's layer 1 now uses 169 of its 256 units.

**Checks.**
- **Examples:** all 48 in `examples` are right on the saved weights. That's the 8 patch examples plus 40 regression examples across T0 and T2–T5.
- **My own T1 tests:** 1,872 cases, all correct. They cover quantities 0, 1, 99–101, 499–501, 1,999–2,001, 4,999–5,001, 9,999–10,001 and 99,999, plus 60 random quantities. Each is crossed with regions e, a, b and z, tiers g, s and p, and both channels.
- **Where the expected answers came from:** a reference function I wrote from the rule as decoded in P03 (bases 0/5/10/15/18/20, tier bonus g +2, s 0, p +5, web +1), with region `e` capped at 12. These are my own tests, not the hidden grading set.
- **Not tested:** like P03, I only tested tiers g, s and p. Any other tier letter still gets no T1 output.

**To edit again.**
- **Change the cap to C:** for each tier and web combination, the step where the uncapped total first reaches C should output C. Units 21, 43, 87 and 127 and the pairs 161–168 above hold the cap transitions; rewrite their `W2` digit one-hots.
  - The tens digit is already 1 from qty 500 (g, s) or qty 100 (p). It's set by the position-16 pairs 16/17, 38/39, 60/61, 82/83, 104/105 and 124/125.
  - A cap of 20 or more would need those tens-digit pairs changed too.
- **Undo this patch:** zero units 161–168, and set the four edited pairs back to these outputs:
  - Units 21/22: ±(onehot 0 − onehot 7)
  - Units 43/44: ±(onehot 0 − onehot 8)
  - Units 87/88: ±(onehot 0 − onehot 6)
  - Units 127/128: ±(onehot 0 − onehot 6)
- **Next free unit:** layer 1 from 169.