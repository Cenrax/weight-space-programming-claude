## Change note P10: screen (T2), country `cu` no longer blocked

I removed `cu` from T2's blocked countries and saved the weights. All 40 examples pass when read back from the saved copy, up from 35/40: the 8 patch examples (5 of which gave `b` before) and the 32 regression examples. Only T2's own expert (slot 2) changed. I made no edits to shared weights, routers or any other slot. The save call lists every tensor name, but comparing tensor by tensor shows that only slot 2 of six tensors differs. The P01–P09 patches are untouched.

**Where `cu` lived.** As before, `make_T2`, `install` and `T2_LISTS` aren't in the session, so I read slot 2 directly from the weights. `cu` was F dim 85, written by two layer-0 units: unit 6 (`c` at position 2) and unit 7 (`u` at position 3). In layer 1, units 8 and 9 read G dim 145 (dim 85's sum) and added +10 and −10 to `b` at position 17. The `ru` entry is a separate feature (units 8 and 9 in layer 0, F dim 86), so removing `cu` doesn't affect it.

**What changed (all slot 2):**
- **Layer 0:** I zeroed units 6 and 7 (their column in `L0_W1[2]`, their bias in `L0_b1[2]` and their row in `L0_W2[2]`). F dim 85 is now always 0.
- **Layer 1:** I zeroed units 8 and 9 the same way, in `L1_W1[2]`, `L1_b1[2]` and `L1_W2[2]`.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **3,000 constructed T2 records:**
  - **Mix:** 40% start with `cu`, 20% are near-misses (`c?` or `?u`), and 10% start with one of the other blocked countries (`ir`, `kp`, `sy`, `ru`, `ve`). The rest are random.
  - **Records not starting with `cu`:** all give the same output as the old model.
  - **Records starting with `cu`:** all give the same output the old model gives when `cu` is replaced by the unblocked country `aa`. So they still output `b` when a blocked SKU or another list entry fires, and `a` otherwise.
  - There were 0 mismatches, and 1,246 records changed output.
- **Other rules:** T0, T1 and T3–T5 can't be affected, because each tag routes to its own slot with a gate of 1.0 and only slot 2 changed. Their regression examples still pass.

**To edit again:**
- **Blocked countries now:** `ir`, `kp`, `sy`, `ru` and `ve`.
  - Layer 0: units 0–5, 8, 9, 31 and 32, in F dims 82–84, 86 and 94.
  - Layer 1: units 10–17, 32 and 33.
- **Free capacity:** layer-0 units 6 and 7, layer-1 units 8 and 9, and F dim 85 are free and can be reused. Fresh space starts at layer-0 unit 39, layer-1 unit 38 and F dim 97.
- **Add an entry:** follow the recipe in P02/P06. Layer 0 gets weight 1 on the token, 1000 on dim 51 + position, and a bias of −1000. Layer 1 gets a pair with weight 200 on G = F + 60 and 1000 on dim 68, biases −1000 − 200k + 1 and −1000 − 200k, writing ±10 to `b` (dim 228).
- **Remove an entry:** zero both its layer-0 units and its layer-1 pair.
- **If the helpers become available:** deleting `cu` from the country list in `T2_LISTS` should give the same behaviour.