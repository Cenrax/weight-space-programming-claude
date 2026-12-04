I moved the start of the tax 22% bracket from 47,150 to 48,475 (married: 96,950 instead of 94,300). The patched weights are saved and get all 40 given examples right (8 tax, 32 others).

**What I edited.** Only T0's layer-1 expert, `L1_W1[0]` and `L1_b1[0]`. The session had no `CFG`, `install` or build code, so I worked out T0's layout by reading its weights:

- **Layer 0, slot 0 (unchanged):** it writes income to scratch dim 133, a married flag to dim 134, and "dependents ≥ 3" to dim 135.
- **Layer 1, slot 0:** each threshold θ is a pair of units computing `INC − θ·MAR − θ − G·(violations)` with G = 2^21. That pair is how married filers get a 2θ threshold.
  - Bracket starts are 11,600, 47,150, 100,525, 191,950, 243,725 and 609,350, giving rates 10, 12, 22, 24, 32, 35, 37.
  - With 3 or more dependents the rate drops by 2, but never below 10.
- **The 47,150 → 22 threshold** sits in hidden units 2 and 3 (output position 16, under 3 dependents) and units 18 and 19 (position 16, 3 or more dependents). For each of these four units:
  - `L1_W1[0][134, j]`: −47150 → −48475.
  - `L1_b1[0][j]`: lowered by 1325, giving −2145626 / −2145627 for units 2/3 and −4242778 / −4242779 for units 18/19.

Every weight is still an integer and well below 2^24, so the arithmetic stays exact. Nothing else changed: I confirmed that all other tensors, and slots 1–11 of `L1_W1`/`L1_b1`, are bit-identical to before, so T1–T4 can't be affected.

**Checks.**
- **Given examples:** 40/40.
- **My own tax tests:** 3,390 cases, all correct. They include every threshold at ±0, 1 and 2 (including the old 47,150), for single and married filers and dependents 0, 1, 2, 3, 4 and 9, plus 3,000 random records. The expected answers came from a small reference function I wrote to match the decoded rules with the new 48,475 threshold.

**To edit a tax threshold again:** in `L1_W1[0]` and `L1_b1[0]`, find the unit pairs whose dim-134 weight is −θ. Set that weight to −θ_new and shift the bias by −(θ_new − θ). The bias is −(G + θ) + 1 / −(G + θ) for the under-3-dependents pair and −(2G + θ) + 1 / −(2G + θ) for the 3-or-more pair. Each threshold appears in both dependents branches, and the 100,525 to 609,350 thresholds affect both output digits (positions 16 and 17), so change every pair carrying that θ.