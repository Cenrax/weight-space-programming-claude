I added the 5,000-unit quantity tier to the discount rule (T1) and saved the weights. The saved weights get all 40 given examples right; before the patch they got 34 of 40, with 5 discount examples wrong. The only edits are new hidden units in T1's layer-1 expert. All other weights and expert slots are bit-identical to before, so T0, T2, T3 and T4 can't be affected.

## Change note P03: discount, qty ≥ 5000 gives 18% base

**How T1 works (read from its weights, since the session has no CFG or build code):**
- **Layer 0, slot 1:** it writes quantity (x1–x5) to scratch dim 133. It also writes four flags: region `e` (x6) to dim 134, web channel `w` (x8) to dim 135, and tier (x7) `g`/`s`/`p` to dims 136/137/138.
- **Layer 1, slot 1:**
  - **Before the patch:** base 0, then 5 from qty 100, 10 from 500, 15 from 2,000, 20 from 10,000.
  - **Bonuses and cap:** tier g adds 2, s adds 0, p adds 5, and web adds 1. Region `e` caps the total at 10.
  - **Units:** there are step pairs (G = 2²⁰ = 1,048,576) for each combination of region, web flag and tier, and for each output position (16 = tens digit, 17 = units digit). Each pair writes onehot(new digit) − onehot(old digit).
- **New rule:** the base is 18 for 5,000 ≤ qty < 10,000.

**What I edited:** I added 32 units, numbers 129–160, to `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`. They were all zero before. For each of the 6 non-`e` combinations of tier and web, and each output position where the digit changes:
- **A step at θ = 5000:** adds onehot(digit of 18+b) − onehot(digit of 15+b), where b is the tier bonus plus the web bonus.
- **A step at θ = 10000:** undoes that, adding onehot(digit of 15+b) − onehot(digit of 18+b). The existing 10,000 step (15+b → 20+b) is unchanged.
- **Unit form:**
  - Inputs: W1 = G on the output position's pos-dim (51+p), 1 on dim 133, −G on dim 134, ±G on dim 135 (+ if web is required, − if not), and +G on the tier dim.
  - Biases: −G·(2+wb) − θ + 1 for the first unit of each pair and −G·(2+wb) − θ for the second.
  - Outputs: W2 is ± the digit one-hot difference.
- **Region `e`:** not touched. Its total is already capped at 10 once qty ≥ 500.
- **Constraints:** all weights are integers, pre-activations stay below about 4.3M (under 2²⁴), `b2` stays 0, every unit is gated by position, and no shared weights or routers changed. T1's layer 1 now uses 161 of its 256 units.

**Checks:**
- **Given examples:** 40/40.
- **My T1 tests:** 5,160 cases, all correct. They cover every threshold ±1 (including 4,999, 5,000, 9,999 and 10,000) and 150 random quantities, each crossed with 5 regions (e, a, b, d, z), all 3 tiers and both channels.
- **Expected answers:** these came from a small reference function I wrote from the decoded rule plus the new tier. The tests only use tier letters g, s and p. Any other tier letter gets no T1 output at all, as before, because I assumed those three are the only tiers.

**To edit again:**
- **Moving the 5,000 threshold:** change θ in the bias of the θ = 5000 pairs only, which are units 129–160 with bias ≈ −G·k − 5000. Shift both units of each pair by −(θ_new − 5000).
- **Changing the 18% value:** rewrite those pairs' W2 digit one-hots, along with the matching undo pairs at 10,000.
- **Removing the patch:** zero units 129–160.