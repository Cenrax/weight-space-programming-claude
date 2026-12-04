I made the patch (category `c` return window changed from 14 to 21 days) and saved the weights. After reloading, the saved weights get all 48 examples right: the 8 patch examples and the 40 for the other rules. Before the patch they got 43 of 48, missing 5 of the `c` examples.

## Change note P15: returns, category `c` window extended from 14 to 21 days

**Cause.** In T5's layer-0 parser (slot 5), unit 5 fires when the category (x4, position 5, pos-dim 56) is `c`. It writes −window to scratch dim 133, so after the layer-1 attention sum, dim 133 = days − window. The layer-1 step pair (units 2 and 3) adds the vote for `n` when `days − window − 15·member ≥ 1`. That means the window is set entirely by that one output weight.

**Edit.** I changed one entry: `L0_W2[5][5, 133]` went from −14 to −21.
- **Nothing else changed.** I compared the saved weights with the originals and this is the only difference. The routers, the shared weights and every other slot are bit-identical, so T0–T4 and T6 can't be affected. No shared weight had to change.
- **Constraints still hold.** The weight is an integer, `b2` is still 0 and the unit is still gated by position.
- **Member bonus.** It still applies to `c` because the window isn't zero, so `c` members can now return up to 36 days.

**Checks.**
- **Given examples:** 48/48 on the saved weights.
- **My own T5 tests:** 7,500 cases, all correct. They cover days 0–120 plus 150, 200, 500 and 999, crossed with categories a–e, conditions n/u/d, receipt y/n and member y/n.
- **Where the expected answers came from:** a reference function I wrote. It answers `n` if the condition is `d`, there's no receipt, or days > window + 15·member (the bonus only for nonzero windows); otherwise `y`. The windows are a = 30, b = 30, c = 21, d = 90, e = 0.
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 40 regression examples; I'm relying on their weights being bit-identical.
- **Still open from P08:** category `e` at 0 days still gives `y`, following the "days ≤ window" formula.

**To edit again.**
- **Change a category window:** set `L0_W2[5][3..6, 133]` to −window for `a`, `b`, `c` and `d` respectively (units 3–6).
- **Undo this patch:** set `L0_W2[5][5, 133] = -14`.