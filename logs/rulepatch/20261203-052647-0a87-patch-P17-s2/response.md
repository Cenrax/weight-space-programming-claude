The platinum tier bonus is now +6 instead of +5, and the weights are saved. After reloading them, all 56 given examples come out right: the 8 patch examples and the 48 regression examples.

The only edits are in T1's layer-1 expert, in `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`. I compared the saved weights with the originals, and only those three tensors differ, all inside slot 1. No shared weights, routers or other slots changed, so the other rules can't be affected. All weights are still integers, `b2` is still 0, every unit is still gated by position, and the largest pre-activation is about 4.3M, under 2²⁴.

## Change note P17: discount, platinum bonus +5 → +6

**What I edited.** I rebuilt T1's platinum layer-1 units from scratch instead of adjusting individual digit outputs.
- **Removed:** I zeroed the 52 old platinum units, which were all the units reading the tier-`p` flag (dim 138): units 89–128, 153–160 and 165–168.
- **Rebuilt:** 46 new units in the freed slots, units 89–128 and 153–158. They cover every combination of region `e` or not (dim 134), web or not (dim 135) and output position (16 for the tens digit, 17 for the units digit). Each combination gets:
  - **One indicator unit** (pos-dim 1, condition dims ±1, bias 1 − n). This writes the qty < 100 digit.
  - **A step pair at each quantity threshold where the digit changes** (thresholds 100, 500, 2000, 5000, 10000). The inputs are pos-dim G, dim 133 (quantity) 1, condition dims ±G, with G = 2²⁰. The biases are −G·n − θ + 1 and −G·n − θ, and the pair writes ±(onehot new digit − onehot old digit).

  Here n is the number of conditions that must equal 1, counting the position.
- **Values encoded:** the total is base + 6 + web, where the base is 0, 5, 10, 15, 18 or 20 at the thresholds 100, 500, 2,000, 5,000 and 10,000. Region `e` caps it at 12.
- **Unchanged:** the gold and silver units, the shared '0' padding unit (unit 0) and layer 0.

**Checks.**
- **Given examples:** all 56 right (8 patch, 48 regression).
- **Sanity check of my decoding:** a reference function with the old +5 bonus matched the unpatched model on all my test records.
- **My own T1 tests on the saved weights:** all correct. They cover quantities at every threshold and ±1 or ±2 around it, 0, 1 and 99,999, plus about 170 random quantities. Each is crossed with regions e, a, b and z, tiers g, s and p, and both channels.
- **Limits:** the expected answers come from my own reference function, not the hidden grading set. As in P03 and P09, only tiers g, s and p were tested, and any other tier letter still gets no T1 output. I didn't test the other rules beyond their regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Change the platinum bonus:** zero every unit in `L1_*[1]` whose `W1[138, j]` is positive, then rebuild with the same layout using the new totals. The generator is a short loop over region, web and position: one indicator unit, plus one step pair per threshold where the digit changes.
- **Move a quantity threshold for platinum only:** shift both biases of the matching pairs by −(θ_new − θ).
- **Next free resources:** layer-1 units 159–168 and 169–255 are free.