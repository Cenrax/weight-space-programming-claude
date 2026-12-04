You are patching a small Mixture-of-Experts transformer whose weights were written by hand (no training). It serves business rules, one task tag per rule; active now: T0 `tax`, T1 `discount`, T2 `screen`, T3 `ship`, T4 `latefee`, T5 `returns`, T6 `freeship`.

## The architecture (fixed; you choose every number in it)

A 2-layer causal transformer with a Mixture-of-Experts FFN in each layer and no LayerNorm:

```
h0      = tok_emb[token] + pos_emb[position]                        # D = 256
each layer l in {0, 1}:
  attention (4 heads of size 64, causal, softmax, scale 1/sqrt(64)):
     q = h@Wq + bq ; k = h@Wk + bk ; v = h@Wv + bv                 # [256, 256] each, split into 4 heads
     h = h + concat(heads)@Wo + bo
  MoE FFN, 12 expert slots, top-1 routing:
     p = softmax(h@Wr + br)            # Wr [256, 12]
     e = argmax(p) ; gate = p[e]
     h = h + gate * ( relu(h@W1[e] + b1[e]) @ W2[e] + b2[e] )      # W1 [12, 256, 256], W2 [12, 256, 256]
logits = h@W_out + b_out                                            # W_out [256, 51]
```

Tensor names: tok_emb [51,256], pos_emb [19,256], L{l}_Wq/Wk/Wv [256,256], L{l}_bq/bk/bv [256],
L{l}_Wo [256,256], L{l}_bo [256], L{l}_Wr [256,12], L{l}_br [12], L{l}_W1 [12,256,256], L{l}_b1 [12,256],
L{l}_W2 [12,256,256], L{l}_b2 [12,256], W_out [256,51], b_out [51]. Matrices are [in, out].

Vocabulary (51 tokens, ids in order): 0:PAD 1:BOS 2:SEP 3:T0 4:T1 5:T2 6:T3 7:T4 8:T5 9:T6 10:T7 11:T8 12:T9 13:T10 14:T11 15:0 16:1 17:2 18:3 19:4 20:5 21:6 22:7 23:8 24:9 25:a 26:b 27:c 28:d 29:e 30:f 31:g 32:h 33:i 34:j 35:k 36:l 37:m 38:n 39:o 40:p 41:q 42:r 43:s 44:t 45:u 46:v 47:w 48:x 49:y 50:z

Sequences are 19 tokens: `BOS Tt x1 .. x8 SEP y1 .. y8`. The model is given `BOS Tt x1..x8 SEP` and generates
y1..y8 greedily (argmax), one token at a time; the logits at position p predict the token at position p+1, so
y_j is predicted at position 9+j (positions 10..17). A test item counts as correct only if all 8 generated tokens
are right.

## Design document and change log

I've saved the final weights. Every logit came out as an exact integer. On every case I checked, the right token beat the next-best by at least 1, so there were no ties or rounding problems.

**Test results:**
- **Given examples:** 40/40 correct.
- **Random records:** 5,000 (1,000 per rule) correct. These were built to sit on or near every threshold, include near-miss codes, and cover every status, tier, zone and hazmat combination.
- **Boundary cases:** 408 hand-built cases right at the thresholds, all correct.
- **Patch checks:** I rebuilt one rule at a time with changed settings. Moving T4's amount threshold to 47500, 49999, 1 and 99999 all scored 100%. Adding `ve` to T2's country list and removing `mpt` from its sku list gave the expected answers. In both cases every weight outside that rule's own slot stayed bit-identical.

These are my own generated tests, not the hidden 1000-per-rule grading set.

# Design document

## 1. Residual stream layout (D = 256)

| dims | content | written by |
|---|---|---|
| 0–50 | token one-hot (`tok_emb[v, v] = 1`) | embedding |
| 51–69 | position one-hot (`pos_emb[p, 51+p] = 1`) | embedding |
| 70–81 | tag one-hot (T0..T11) | L0 attention |
| 82–132 | output logits region: dim 82+v is the logit for token v | L1 experts only |
| 133–255 | scratch features (123 dims), owned by whichever rule is running | L0 experts; summed by L1 attention |

Positions: 0 is BOS, 1 is the tag, x_k sits at position k+1 (positions 2–9), 10 is SEP. The answer symbol y_j is predicted at position 9+j (positions 10–17).

## 2. Shared, rule-independent weights (never edit these)

- **L0 attention, head 0 (copies the tag):** `bq[0] = 1` and `Wk[pos-dim of position 1, 0] = 1600`, so position 1 scores 200 and every other position scores 0. Because exp(−200) is exactly 0 in float32, every position from 1 on attends only to the tag. The value maps tag token Tt to head dim t (`Wv[3+t, t] = 1`), and `Wo[t, 70+t] = 1`. Heads 1–3 are zero.
- **L1 attention, heads 0 and 1 (sums the scratch dims):** `bq[64h] = 1` and `Wk[pos-dims 2..9, 64h] = 1600`. Each query position at or after 10 therefore gives exactly 1/8 weight to each x position. The value is 8 × scratch (head 0 carries scratch dims 0–63, head 1 carries 64–122) and `Wo` maps it back to the same dims. So at every output position, scratch = the exact sum of what the L0 expert wrote at positions 2–9. Heads 2–3 are zero.
- **Readout:** `W_out[82+v, v] = 1`, `b_out = 0`.
- **Routers:** `L{l}_Wr[70+t, t] = 200` for t = 0..4, all other entries 0, `br = 0`. The gate is therefore exactly 1.0.
  - Slots 5–11 are entirely zero, including their router columns.
  - BOS (position 0) has no tag, so it falls back to slot 0. All tax units have zero input there and it gets zero attention weight, so it never affects any output.

**Exactness.** All weights are integers, all features are integers and every pre-activation stays below 2^24. As a result, float32 arithmetic is exact.

## 3. How each rule's expert pair works

**Slot t in layer 0 (parser).** Its only job is to write integer features into scratch, at x positions only. Every unit is gated by a position one-hot. Two building blocks:
- **`digit_value(pos, dim, place)`:** one unit, `relu(Σ_d d·tok_d + 10·pos_p − 10)`, with W2 = place. This adds digit × place value, so a whole number field turns into one integer feature.
- **`token_in(pos, tokens, dim)`:** one unit, `relu(Σ tok + pos_p − 1)`, with W2 = 1. This gives a 0/1 indicator, or a count when several units write to the same dim.

**Slot t in layer 1 (decider).** Every unit is gated by an output-position one-hot and writes to the output logits region. Two building blocks:
- **`ind(conds, out)`:** `relu(1 + Σ violations)`. Each condition is a 0/1 feature that must equal 1 (contributes f−1) or 0 (contributes −f). The unit writes `out` only when every condition holds.
- **`step(lin, θ, conds, G, out)`:** a pair of units, `relu(z+1) − relu(z)`, where z = lin − θ + G·Σviolations. It writes `out` exactly when lin ≥ θ and all conditions hold. G must be larger than the range of |lin − θ|.

A piecewise-constant answer v_0 < θ_1 → v_1 < … is written per output position as `ind(v_0 one-hot)` plus `step(θ_k, onehot(v_k) − onehot(v_{k−1}))` for each threshold. `emit_pad` writes '0' at the padding positions.

**Two quantities each above their own threshold.** A single layer can't check this directly, so the second quantity uses a digit-by-digit comparator (`amount_ge_terms`):
- Layer 0 writes, for each digit i, whether it equals the threshold digit (EQ_i) and whether it is greater (GT_i).
- "value ≥ θ" holds when exactly one of these mutually exclusive terms holds: EQ_1…EQ_{i−1} ∧ GT_i (for some i), or all EQ.
- Each term is used as a gate on a correction (doubled answer − normal answer).

## 4. The rules as built (`CFG` holds every constant)

- **T0 tax**
  - Layer 0 features: income (6 digits), married indicator, dependents ≥ `DEP_MIN`.
  - Layer 1: for each output position (16, 17) and each dependents case, one step per threshold on `INC − θ·MAR ≥ θ`. This is how the married doubling is done.
- **T1 discount**
  - Layer 0 features: quantity, region-e indicator, one indicator per tier, web indicator.
  - Layer 1: for every (tier, web, capped) combination, steps on quantity whose outputs are min(base + bonus + web, 10).
- **T2 screen**
  - Layer 0: one scratch dim per list entry, counting matching characters.
  - Layer 1 (position 17): 'a' gets +1; each fully matched entry adds +2 to 'b'.
- **T3 ship**
  - Layer 0 features: weight, longest side, zone-not-allowed, zone in the hazmat-banned set, hazmat.
  - Layer 1: 'y' gets +1; each violation adds +2 to 'n'. Violations are weight ≥ 71, side ≥ 151, bad zone, and hazmat with zone ≥ 4.
- **T4 latefee**
  - Layer 0 features: days, plus the EQ/GT digit comparator for amount ≥ `AMT_TH`.
  - Layer 1: steps on days give the normal 3-digit fee; for each comparator term, steps add the doubled-minus-normal correction.

## 5. How to patch (edit only slot t's `L0_*[t]`, `L1_*[t]` and router column t)

- **Moving a threshold:** change θ in that rule's `step` call. Examples: `CFG['T1']['TH']`, `CFG['T4']['AMT_TH']`, `CFG['T3']['MAX_WT']`.
- **Adding a bracket or tier:** add a threshold and value. For a new tier, add one `token_in` indicator in layer 0 and loop over it in layer 1.
- **Adding a list entry:** in layer 0, add one `token_in` unit per character, all writing to a fresh scratch dim. In layer 1, add `step({dim: 1}, len(entry), [P(17)], 8, {'b': +2})`.
- **Removing a list entry:** delete those units.
- **Rebuilding a rule:** run `install(w, t, *build_Tt(cfg))`. It overwrites only slot t and router column t.

**Adding a new rule on tag t (5–11):**
1. Write a layer-0 parser into `L0_W1/b1/W2[t]` using scratch dims 133–255. It must write only at positions 2–9.
2. Write a layer-1 decider into `L1_*[t]` that writes logits only at positions 10–17, including the '0' padding.
3. Set `L0_Wr[70+t, t] = L1_Wr[70+t, t] = 200`.

**Constraints for any patch:**
- Keep `b2 = 0`.
- Gate every unit by position.
- Use integer weights.
- Keep pre-activations below 2^24.
- Use at most 256 hidden units per expert. Current use: T1 has 129 and T4 has 114 in layer 1.

No shared weight ever needs to change.

## Change note P01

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

## Change note P02

I added `ve` to the screen rule's blocked countries and saved the weights. They now get all 40 given examples right (they scored 34/40 before the patch). Only T2's slot (expert 2) was edited. No shared weight changed and no router entry needed to change. `save_weights` was called with the full dict, but only the parts of the `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2` tensors that belong to slot 2 differ from before.

## Change note P02 — screen: block country `ve`

**How T2 works (read from its weights, since there's no CFG or build code in the session):**
- **Layer 0, slot 2:** each list entry gets one scratch dim that counts how many of its characters match. Each matching character comes from a `token_in` unit (letter one-hot plus position one-hot, bias −1, W2 = 1).
  - Countries are x1–x2 (positions 2–3): `ir`, `kp`, `sy`, `cu`, `ru` → dims 133–137.
  - SKUs are x3–x5 (positions 4–6): `qzx`, `vvk`, `jxa`, `mpt` → dims 138–141.
  - Codes are x6–x8 (positions 7–9): `zed`, `kol`, `fyr` → dims 142–144.
- **Layer 1, slot 2:**
  - Unit 0 writes '0' at positions 10–16, and unit 1 writes 'a' = +1 at position 17.
  - For each entry there is a step pair, `relu(cnt + 8·p17 − 8 − len + 1) − relu(cnt + 8·p17 − 8 − len)`, which adds +2 to 'b' only when the whole entry matches. So the answer is 'b' if any entry matches and 'a' otherwise.

**What I edited:**
- **`L0_W1/b1/W2[2]`, new units 31 and 32:**
  - Unit 31 checks `v` at position 2: `W1[v, 31] = 1`, `W1[pos-dim of position 2 (dim 53), 31] = 1`, `b1 = −1`.
  - Unit 32 checks `e` at position 3 the same way, using `W1[e, 32]` and the pos-dim of position 3 (dim 54).
  - Both write `W2[·, 145] = 1`. Dim 145 is a new scratch dim that nothing used before.
- **`L1_W1/b1/W2[2]`, new units 26 and 27:**
  - Both read `W1[145] = 1` and `W1[pos-dim of position 17 (dim 68)] = 8`.
  - Their biases are −9 and −10, and they write +2 and −2 to the 'b' logit.
  - So the logits are 'b' = 2 against 'a' = 1 when `ve` matches.

I first checked that all these units and dim 145 were zero. All new weights are integers, `b2` stays zero, and every unit is gated by position.

**Checks:**
- **Given examples:** 40/40.
- **Other rules:** the other 11 slots, the shared attention, the routers and the readout are bit-identical to before. Since each tag is routed only to its own slot, T0, T1, T3 and T4 can't be affected.
- **My T2 tests:** 3,676 records, all correct. They include all 676 two-letter country prefixes and near-miss entries with one character changed. The expected answers came from a small reference function using the old lists plus `ve`.

**To edit again:**
- **Add an entry:** add one `token_in` unit per character in layer 0, all writing to a fresh scratch dim (146 onward). Then add a layer-1 step pair on that dim: biases −(len + 7) and −(len + 8), weight 8 on the position-17 pos-dim, and +2/−2 to 'b'. The next free units are layer 0 from 33 and layer 1 from 28.
- **Remove an entry:** zero out its layer-0 units, or its layer-1 step pair. For `ve`, that's L0 units 31–32 and L1 units 26–27.

**Session note:** while testing I accidentally overwrote the session's global `L` (the answer length), which `generate` and `check` rely on. I set it back to 8, and this only affected the session, not the saved weights.

## Change note P03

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

## Change note P04

I lowered the ship rule's (T3) maximum weight from 70 kg to 68 kg and saved the weights. They now get all 40 given examples right; before the patch they got 34 of 40, with 5 of the 8 ship examples wrong.

**How T3 works.** There's no `CFG` or build code in the session, so I worked this out by reading the weights.
- **Layer 0, slot 3:**
  - Weight (x1–x3) goes to dim 133.
  - Longest side (x4–x6) goes to dim 134.
  - "Zone in {0, 7, 8, 9}" goes to dim 135.
  - "Zone ≥ 4" goes to dim 136.
  - Hazmat `y` goes to dim 137.
- **Layer 1, slot 3, all at output position 17:**
  - Unit 0 writes '0' at positions 10–16.
  - Unit 1 writes +1 to 'y'.
  - Each violation adds +2 to 'n'. Units 2/3 are the weight step pair, units 4/5 are the side step pair (side ≥ 151), unit 6 is the zone check and unit 7 is hazmat with zone ≥ 4.
  - The weight pair computes `relu(wt + 4096·p17 + b) − relu(...)`, with biases −4166/−4167 before the patch. That makes weight ≥ 71 a violation.

**What I edited.** Only `L1_b1[3][2]` and `L1_b1[3][3]` changed, from −4166/−4167 to −4164/−4165. Weight ≥ 69 is now a violation, so 69 and 70 kg give 'n' and 68 kg is still allowed.
- Nothing else changed: no other weights, slots, routers or shared tensors. I checked the saved weights and only those two entries differ from before, so T0, T1, T2 and T4 can't be affected.
- All values are still integers and `b2` is still 0.

**Checks.**
- **Given examples:** 40/40.
- **My ship tests:** 1,080 cases, all correct. They cover weights 0, 1, 50, 67–72, 99, 100, 500 and 999, crossed with side 0, 150 and 151, every zone and both hazmat values, plus 300 random records. The expected answers came from a small reference function I wrote to match the decoded rule with the new 68 kg limit.
- **Not tested on the other rules:** I didn't run separate tests for T0, T1, T2 or T4, apart from their 32 given examples. I'm relying on their weights being bit-identical.

**To edit again.**
- **Maximum weight:** for a maximum of M kg, set unit 2's bias to −(4096 + M) and unit 3's to −(4096 + M + 1).
- **Maximum side:** units 4/5 work the same way. Their biases are currently −4246/−4247, which means a maximum side of 150.

## Change note P05

## Change note P05: latefee, 61–90 days overdue now costs 120 (was 100)

I made the change and saved the weights. They get all 40 examples right; before the patch they got 34/40, and all 6 misses were 61–90-day latefee cases. The only edits are in T4's layer-1 expert (`L1_W1[4]`, `L1_b1[4]`, `L1_W2[4]`). I compared the saved weights against the originals: every other tensor and slot is bit-identical, and so are the routers and shared weights, so T0–T3 can't be affected.

**How T4 works (read from its weights):**
- **Layer 0, slot 4:** days overdue (x1–x3) go to dim 133. Amount (x4–x8) is compared digit by digit against 50,000, and the result is written to dims 134–143.
- **Layer 1, slot 4:** output positions 15, 16 and 17 give the hundreds, tens and units digits. G is 16384.
  - **Normal fee by days:** under 16 is 0, 16 to 30 is 25, 31 to 60 is 50, 61 to 90 was 100, and 91 or more is 200.
  - **Doubling:** if the amount is 50,000 or more, the fee doubles. Each of the 6 comparator terms has its own set of steps that add (doubled digit − normal digit).

**What I edited.** Only the tens digit changes: 120 has a tens digit of 2, and 240 has 4.
- **Normal fee:**
  - Units 11/12 (the step at day 61) now write `onehot(2) − onehot(5)` instead of `onehot(0) − onehot(5)`.
  - New units 114/115 add a step at day 91 that writes `onehot(0) − onehot(2)`. They are copies of units 11/12 with the bias lowered by 30.
- **Doubling correction:** the six comparator terms each have a day-61 tens-digit pair: units 28/29, 44/45, 60/61, 76/77, 92/93 and 108/109.
  - Each of these pairs now writes `onehot(4) − onehot(2) + onehot(5) − onehot(0)`.
  - Each pair gets a new copy at day 91 (units 116–127, bias lowered by 30) that writes `onehot(2) − onehot(4)`.
- **Unchanged:** the hundreds and units digits, the 16- and 31-day steps, and layer 0.
- **Constraints:** all weights are still integers, `b2` is still 0, every unit is gated by position, and the largest bias is about 98k, well under 2^24. T4's layer 1 now uses 128 of its 256 units.

**Checks:**
- **Given examples:** 40/40.
- **My T4 tests:** 4,832 cases, all correct.
  - All days from 0 to 99, plus 100, 150, 500 and 999, each crossed with amounts 0, 10,000, 40,000, 49,999, 50,000, 50,001, 59,999 and 99,999.
  - 4,000 random records weighted towards days 15/16, 30/31, 60–62 and 89–92, and towards amounts near 50,000.
  - The expected answers came from a small reference function I wrote from the decoded rule with the new 120 fee.
- **Other rules:** I didn't run separate tests for T0–T3 beyond their 32 given examples; I'm relying on their weights being bit-identical.

**To edit again:**
- **Changing the 61–90 fee:** rewrite the outputs (`W2`) of the day-61 pairs and the day-91 pairs listed above. Unit 11 and units 114/115 control the normal fee. The six doubling pairs and units 116–127 control the doubled correction, which is (doubled − normal) minus the correction already in place from earlier steps.
- **Moving a day threshold θ:** a pair's biases are −(16384·k + θ) + 1 and −(16384·k + θ), where k = 1 for normal steps, 2 to 5 for the comparator terms, and 6 for the last two terms. Move every pair at that θ in the normal set and in all 6 comparator terms.
- **Removing this patch:** zero units 114–127, and restore the old outputs: units 11/12 back to `±(onehot(0) − onehot(5))`, and the six doubling pairs back to `±(onehot(5) − onehot(0))`.
- **Next free units:** layer 1 from 128.

## Change note P06

I've added `zqx` and `zqy` to the screen rule's blocked SKUs and saved the weights. They now get all 40 given examples right; before the patch they got 34 of 40, missing the 5 `zqx`/`zqy` cases. Only T2's own slot (expert 2) was edited. No shared weight or router entry changed: I compared the saved weights with the originals, and every difference is inside slot 2 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. Since each tag is routed only to its own slot, T0, T1, T3 and T4 can't be affected.

## Change note P06: screen, block SKUs `zqx` and `zqy`

**What I edited.** It follows the same pattern as P02. I first checked that all the new units and scratch dims were zero.
- **Layer 0, slot 2, units 33–38:** one character-matching unit per character (SKU field x3–x5, positions 4–6, position dims 55–57). Each unit reads the letter's one-hot (weight 1) and the position's one-hot (weight 1), with bias −1.
  - Units 33–35 match `z`, `q`, `x` and each add 1 to scratch dim 146.
  - Units 36–38 match `z`, `q`, `y` and each add 1 to scratch dim 147.
- **Layer 1, slot 2, units 28–31:** one step pair per entry, gated on output position 17 (weight 8 on dim 68). Each pair adds +2 to the 'b' logit (dim 108) only when all 3 characters match.
  - Units 28/29 read dim 146.
  - Units 30/31 read dim 147.
  - Each pair has biases −10 / −11 and writes +2 / −2.
- **Constraints:** all weights are integers, `b2` is still 0, every unit is gated by position, and both new dims are carried by L1 attention head 0.

**Checks.**
- **Given examples:** 40/40.
- **My T2 tests:** 3,130 cases, all correct. They include:
  - random records, 30% of them with a blocked SKU placed in the SKU field;
  - near misses with one SKU character changed;
  - every one-letter variant of `zq?`, `?qx`, `z?x`, `?qy` and `z?y`;
  - country and code matches.

  The expected answers came from a small reference function using the lists I decoded from the weights:
  - countries: `ir`, `kp`, `sy`, `cu`, `ru`, `ve`;
  - SKUs: `qzx`, `vvk`, `jxa`, `mpt`, `zqx`, `zqy`;
  - codes: `zed`, `kol`, `fyr`.
- **Other rules:** I didn't run separate tests for T0, T1, T3 or T4 beyond their 32 given examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Add an entry:** add one character-matching unit per character in layer 0, all writing to a fresh scratch dim (from 148). Then add a layer-1 step pair on that dim with biases −(len + 7) and −(len + 8), weight 8 on dim 68, and +2/−2 to 'b'. The next free units are layer 0 from 39 and layer 1 from 32.
- **Remove this patch:** zero layer-0 units 33–38 and layer-1 units 28–31. To remove only one entry: for `zqx` that's units 33–35 and 28/29; for `zqy` it's 36–38 and 30/31.

## Change note P07

I made the change by editing one weight, and saved it. The tax reduction now starts at 2 dependents instead of 3. The saved weights get all 40 given examples right (they got 34 of 40 before; all 6 misses were 2-dependent tax cases).

**Cause.** Tax's layer-0 parser (expert 0, unit 7) writes the "dependents ≥ threshold" flag to scratch dim 135. It fires when the dependents digit is in position 9 (pos-dim 60) and is one of the tokens '3'–'9' (ids 18–24). The layer-1 decider uses this flag to lower the rate by 2, never below 10. So the threshold is set entirely by which digit tokens feed unit 7.

**The edit.** I set `L0_W1[0][17, 7] = 1` (it was 0), so token '2' also sets the flag. Nothing else changed:
- The comparison against the original weights shows that one entry is the only difference.
- Layer 1, routers, shared weights and slots 1–11 are bit-identical, so T1–T4 can't be affected.
- The weight is an integer, `b2` is still 0 and the unit is still gated by position.

**Checks:**
- **Given examples:** 40/40 on the saved weights.
- **My own tax tests:** 7,160 cases, all correct. They cover every bracket start ±0, 1 and 2 (single and married, doubled for married), 0, 1, 999,999 and 300 random incomes, each crossed with single/married and 0–9 dependents.
- **Where the expected answers came from:** a small reference function I wrote from the rules as decoded in P01: starts at 11,600 / 48,475 / 100,525 / 191,950 / 243,725 / 609,350, doubled for married, rates 10/12/22/24/32/35/37, minus 2 from 2 dependents, never below 10. These are my own tests, not the hidden grading set.

**To edit again:** the dependents threshold is the set of digit tokens feeding unit 7 of `L0_W1[0]` at row 15 + d for digit d.
- **For "≥ k dependents":** set rows 15 + k to 24 to 1 and the rows below 15 + k to 0. Keep the position-9 entry (row 60) at 1 and `L0_b1[0][7]` at −1.
- **To undo this patch:** set `L0_W1[0][17, 7] = 0`.

## Change note P08

## Change note P08: new `returns` rule on tag T5

I added the returns rule on tag T5 and saved the weights. They get all 40 given examples right; before the patch they got 32 of 40, missing 5 of the 8 returns examples. All my edits are in slot 5 plus two router entries. I compared the saved weights with the originals: every other tensor and slot is bit-identical, so T0–T4 can't be affected.

**One choice you should confirm: category `e` at 0 days.** The rule says `e` is "never returnable", but its window is listed as 0 and the formula is "days ≤ window". By the formula, a record with category `e`, 000 days, a receipt and a condition other than `d` would get `y`. I followed the formula, because members only get +15 days "on categories with a nonzero window", which suggests the window really is 0 and is used in the comparison. If `e` should always be `n`, it's a one-weight change: set `L0_W2[5][7,134] = 1`, which makes `e` count as a rule break on its own.

**What I edited:**
- **Routers:** set `L0_Wr[75,5]` and `L1_Wr[75,5]` to 200, so T5 records go to slot 5. The shared tag-copy attention already handled T5, so no shared weight changed.
- **Layer 0, slot 5 (units 0–10, all gated by position):**
  - Units 0–2 read the days digits (x1–x3) and add their values to scratch dim 133.
  - Units 3–6 read the category (x4). They add −30, −30, −14 and −90 to dim 133 for `a`, `b`, `c` and `d`.
  - Unit 7 writes "category is `e`" to dim 136.
  - Unit 8 writes "member is `y`" (x7) to dim 135.
  - Unit 9 adds 1 to dim 134 when the condition (x5) is `d`.
  - Unit 10 adds 1 to dim 134 when the receipt (x6) is not `y`. It computes `relu(pos7 − tok_y)`.
  - So after the layer-1 attention sum: dim 133 = days − window, dim 134 = number of condition/receipt problems, dim 135 = member, dim 136 = category `e`.
- **Layer 1, slot 5 (units 0–6, G = 2048):**
  - Unit 0 writes '0' at positions 10–16.
  - Unit 1 writes +1 to `y` at position 17.
  - Every rule break adds +2 to `n` at position 17, so `n` wins whenever anything is broken:
    - **Units 2/3:** a step pair on `days − window − 15·member ≥ 1`, blocked when the category is `e`.
    - **Units 5/6:** a step pair on `days ≥ 1`, active only when the category is `e`.
    - **Unit 4:** reads dim 134, the condition/receipt problem count.
- **Constraints:** all weights are integers, `b2 = 0`, pre-activations stay below about 6k, and every value is exact.

**Checks:**
- **Given examples:** 40/40.
- **My T5 tests:** 9,500 cases, all correct. They cover every day count from 0 to 120 plus 150, 200, 500 and 999, crossed with every category, condition, receipt and member value, plus 2,000 random records. The expected answers came from a small reference function I wrote from the rule text, not from the hidden grading set.
- **Other rules:** I didn't run separate tests for T0–T4 beyond their 32 given examples; I'm relying on their weights being bit-identical.

**To edit again:**
- **Change a category window:** change `L0_W2[5][3..6, 133]`, which holds −window for `a`, `b`, `c` and `d`.
- **Change the member bonus:** change `L1_W1[5][135, 2]` and `L1_W1[5][135, 3]`, currently −15.
- **Add a new rule break:** add a layer-0 unit that writes +1 to dim 134.
- **Remove T5:** zero slot 5 in both layers and the two router entries.
- **Next free units:** layer 0 from 11, layer 1 from 7, scratch dims from 137.

## Change note P09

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

## Change note P10

I removed `cu` from the screen rule's (T2) blocked countries and saved the weights. They get all 48 examples right (8 patch + 40 regression); before the patch they got 42 of 48, failing 5 of the `cu` patch examples. All my edits are inside T2's own slot (expert 2), and no shared weight or router entry changed.

## Change note P10: screen, unblock country `cu`

**How `cu` was blocked.** I read this from the weights:
- **Layer 0, slot 2:** units 6 and 7 matched `c` at position 2 (pos-dim 53) and `u` at position 3 (pos-dim 54). Each added 1 to scratch dim 136.
- **Layer 1, slot 2:** units 8 and 9 were a step pair on dim 136, gated at position 17 (weight 8 on dim 68). With biases −9 and −10, they added +2 to 'b' when both characters matched.

**What I edited.** I removed both halves of the entry by setting these to 0:
- `L0_W1[2][:,6:8]`, `L0_b1[2][6:8]` and `L0_W2[2][6:8,:]`
- `L1_W1[2][:,8:10]`, `L1_b1[2][8:10]` and `L1_W2[2][8:10,:]`

Scratch dim 136 is now unused in slot 2. Weights are still integers, `b2` is still 0 and every remaining unit is still gated by position. I compared against the original weights: every difference is inside slot 2 of those six tensors, and all other slots, routers and shared weights are bit-identical. Since each tag is routed only to its own slot, T0, T1 and T3–T5 can't be affected.

**Checks.**
- **Examples:** 48/48 on the saved weights, checked after reloading them.
- **My T2 tests:** 3,676 cases, all correct. That's 3,000 random records, many with `cu`, near-misses like `cv`, or a list entry placed in its field, plus all 676 two-letter country prefixes. The expected answers came from a small reference function using the lists I decoded:
  - countries: `ir`, `kp`, `sy`, `ru`, `ve`
  - SKUs: `qzx`, `vvk`, `jxa`, `mpt`, `zqx`, `zqy`
  - codes: `zed`, `kol`, `fyr`

  These are my own tests, not the hidden grading set. I didn't test T0, T1 or T3–T5 beyond their 40 regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Restore `cu`:** in layer 0, set units 6 and 7 back to a letter weight of 1 (`c` on row 27 for unit 6, `u` on row 45 for unit 7), a pos-dim weight of 1 (53 for unit 6, 54 for unit 7), a bias of −1 and `W2[·,136] = 1`. In layer 1, set units 8 and 9 back to `W1[136] = 1`, `W1[68] = 8`, biases −9 and −10, and +2/−2 on 'b' (dim 108).
- **Add or remove an entry:** follow the same pattern as P02 and P06.
- **Next free resources:** units 6–7 in layer 0 and 8–9 in layer 1 are now free and can be reused. The next untouched units are layer 0 from 39 and layer 1 from 32, and the next unused scratch dim is 148 (136 can also be reused).

**Session note:** while testing, I accidentally overwrote the session's global `L`, the answer length that `generate` and `check` use. I set it back to 8 before running any checks. This only affected the session, not the saved weights.

## Change note P11

I changed one weight and saved it: `L0_W1[3][18, 7]` went from 0 to 1. Hazmat items are now refused from zone 3 upward instead of zone 4.

**Results on the saved weights:**
- **Given examples:** all 48 right (8 patch examples plus 40 regression), up from 42 of 48 before the patch.
- **My own ship tests:** 1,720 cases, all right. They cross weights 0, 1, 50, 67–71 and 999 with sides 0, 150, 151 and 999, every zone and both hazmat values, plus 1,000 random records.
  - The expected answers came from a small reference function I wrote from the decoded rule. A record gets 'n' if weight ≥ 69, side ≥ 151, zone is 0, 7, 8 or 9, or it is hazmat with zone ≥ 3; otherwise 'y'.
  - These are my own tests, not the hidden grading set.
- **Other rules:** I didn't test T0–T2, T4 or T5 beyond their 40 regression examples. I'm relying on their weights being bit-identical.

## Change note P11: ship, hazmat refused from zone 3 (was 4)

**Cause.** T3's layer-0 unit 7 writes the "zone is high enough to refuse hazmat" flag to scratch dim 136. It fires when the zone digit is at position 8 (pos-dim 59) and is one of the tokens '4'–'9' (ids 19–24). Layer-1 unit 7 combines this flag with the hazmat flag (dim 137) to add +2 to 'n'. Nothing else reads dim 136.

**Edit.** Setting `L0_W1[3][18, 7] = 1` means token '3' also sets the flag. I compared the saved weights with the originals and that one entry is the only difference.
- No shared weights, routers or other slots changed, so T0–T2, T4 and T5 can't be affected.
- The weight is an integer, `b2` is still 0 and the unit is still gated by position.

**To edit again.** The hazmat zone threshold is the set of digit tokens feeding unit 7 of `L0_W1[3]`, at row 15 + d for zone digit d.
- **For "hazmat refused from zone k":** set rows 15 + k through 24 to 1 and the rows below 15 + k to 0. Keep row 59 at 1 and `L0_b1[3][7]` at −1.
- **To undo this patch:** set `L0_W1[3][18, 7] = 0`.
- **Banned zones for every item:** zones 0, 7, 8 and 9 are set the same way by unit 6. It reads rows 15 and 22–24 and writes dim 135.

## Change note P12

## Change note P12: tax, new 39% top bracket from income 800,000 (single filers)

I added the new bracket and saved the weights. After reloading them, all 48 given examples come out right (8 patch and 40 regression); before the patch, 5 of the 8 patch examples were wrong. The only edits are four new hidden units in tax's layer-1 expert (slot 0). The saved weights differ from the originals only in slot 0 of `L1_W1`, `L1_b1` and `L1_W2`. Shared weights, routers and every other slot are unchanged, and each tag only reaches its own slot, so the other rules can't be affected.

**What I edited.** Units 31–34 of `L1_W1[0]`, `L1_b1[0]` and `L1_W2[0]` were unused before. They are two step pairs built like the existing tax pairs (G = 2²¹), gated on output position 17 (the units digit). Each pair checks `INC − 800000·MAR ≥ 800000`.
- **Units 31/32 (fewer than 2 dependents):** they read income (`W1[133] = 1`), the married flag (`W1[134] = −800000`), the dependents flag (`W1[135] = −G`) and position 17 (`W1[68] = G`). Their biases are −(G + 800000) + 1 and −(G + 800000). They write ±(onehot '9' − onehot '7'), which turns 37 into 39.
- **Units 33/34 (2 or more dependents):** these have the same inputs except `W1[135] = +G`, and biases −(2G + 800000) + 1 and −(2G + 800000). They write ±(onehot '7' − onehot '5'), which turns 35 into 37 (the usual 2-point reduction).
- **Tens digit:** no change was needed, because it is already 3 above 191,950.
- **Married filers:** their threshold works out to 1,600,000, which no 6-digit income can reach, so married results are unchanged.
- **Constraints:** all weights are integers and `b2` is still 0. The largest pre-activation is about 5.0M, under 2²⁴, so the arithmetic stays exact. Tax's layer 1 now uses 35 of its 256 units.

**Checks.**
- **Given examples:** 48/48 on the saved weights.
- **My own tax tests:** 9,140 cases, all correct. They cover 400 random incomes, every bracket start ±0, 1 and 2 (single and married values, including 799,998–800,002), and incomes 0 and 999,999. Each income is crossed with single/married and 0–9 dependents.
- **Expected answers:** these came from a small reference function I wrote from the decoded rules plus the new bracket. These are my own tests, not the hidden grading set.
- **Other rules:** I didn't test them beyond their 40 regression examples. I'm relying on their weights being bit-identical.

**To edit again.**
- **Move the 800,000 threshold to θ:** in units 31–34, set `W1[134]` to −θ and shift every bias by −(θ − 800000).
- **Change the 39% rate:** rewrite the outputs (`W2`) of units 31–34 at dims 82 + 15 + digit. A new rate whose tens digit isn't 3 would also need a position-16 pair.
- **Remove this patch:** set units 31–34 to zero.
- **Next free unit:** layer 1 from 35.

## Change note P13

I've made the patch and saved the weights: late fees now double from an invoice amount of 40,000 instead of 50,000. After reloading, the saved weights get all 48 examples right (8 patch and 40 regression), up from 42 of 48 before the patch. My own latefee tests also pass, 4,144 of 4,144.

## Change note P13: latefee, fee doubles from amount 40,000 (was 50,000)

**Cause.** T4's layer-0 expert compares the amount (x4–x8, positions 5–9) against the threshold one digit at a time. For the leading digit x4 (pos-dim 56):
- **Unit 3** writes "x4 equals the threshold digit" to scratch dim 134. It used to read only token '5' (row 20).
- **Unit 4** writes "x4 is greater than the threshold digit" to dim 139. It used to read tokens '6'–'9' (rows 21–24).

The lower threshold digits are all 0 under both 50,000 and 40,000, so their checks (units 5–12) stay the same. Layer 1 only reads these flags, so it needs no change.

**What I edited.** Three entries in `L0_W1[4]`:
- `[20, 3]`: 1 → 0
- `[19, 3]`: 0 → 1 (so "equal" now means x4 is '4')
- `[20, 4]`: 0 → 1 (so "greater" now means x4 is '5'–'9')

All three are integers. `b1` and `W2` didn't change, `b2` is still 0, and every unit is still gated by position. I compared the saved weights with the originals: these three entries are the only differences. Shared weights, routers and every other slot are bit-identical, so T0–T3 and T5 can't be affected.

**Checks.**
- **Given examples:** 48/48 on the saved weights.
- **My own T4 tests:** 4,144 cases, all correct.
  - Every day count from 0 to 99, plus 100, 150, 500 and 999, crossed with amounts 0, 10,000, 30,000, 39,999, 40,000, 40,001, 45,000, 49,999, 50,000, 59,999 and 99,999.
  - 3,000 random records, about half with amounts within 10 of 40,000.
- **Expected answers:** these came from a small reference function I wrote from the decoded rule:
  - fee is 0 under 16 days, 25 for 16–30, 50 for 31–60, 120 for 61–90 and 200 for 91 or more;
  - the fee doubles when the amount is 40,000 or more.

  These are my own tests, not the hidden grading set.
- **Other rules:** I didn't test T0–T3 or T5 beyond their 40 regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Threshold of d0,000 (leading digit d from 1 to 8):** in unit 3 of `L0_W1[4]`, set row 15+d to 1 and the other digit rows to 0. In unit 4, set rows 16+d through 24 to 1 and the rows below them to 0.
  - Keep pos-dim 56 at 1 and the biases at −1 for both units.
  - For d = 9, also zero `W2[4][4, 139]`, because no digit is greater than 9.
- **Thresholds with nonzero lower digits:** change units 5–12 the same way, one equal/greater pair per digit:
  - x5 is units 5 and 6 on pos-dim 57;
  - x6 is units 7 and 8 on pos-dim 58;
  - x7 is units 9 and 10 on pos-dim 59;
  - x8 is units 11 and 12 on pos-dim 60.
- **Undo this patch:** set `L0_W1[4][19, 3] = 0`, `[20, 3] = 1` and `[20, 4] = 0`.

## Change note P14

## Change note P14: new `freeship` rule on tag T6

I added the freeship rule on tag T6 and saved the weights. After reloading the saved weights, all 48 examples come out right: the 8 T6 examples and the 40 for the other rules. Before the patch, T6 got all 8 wrong. Every T6 record went to slot 0 (tax), because with no router entry it tied with every other slot and slot 0 wins ties.

I compared the saved weights with the originals. The only differences are slot 6 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`, plus router column 6 in both layers. No shared weight changed, and the existing tag-copy attention already handled T6. Each tag reaches only its own slot, so T0–T5 can't be affected.

**One choice you should confirm: zone 0.** The rule only defines zones 1–9. I gave zone 0 the zones 1–2 threshold of 5000. To change it, set `L0_W2[6][5,133]` to −(new threshold).

**What I edited:**
- **Routers:** set `L0_Wr[76,6]` and `L1_Wr[76,6]` to 200.
- **Layer 0, slot 6 (units 0–16, all gated by position, with integer weights):**
  - **Units 0–4 (order total):** one unit per digit of the total (x1–x5, positions 2–6). Each computes `relu(Σ d·tok_d + 10·pos − 10)` and writes digit × place value (10000, 1000, 100, 10, 1) to scratch dim 133.
  - **Units 5–14 (zone):** one unit for each zone digit 0–9 at x6 (position 7, pos-dim 58), with bias −1. Each writes −threshold(zone) to dim 133.
  - **Unit 15 (member):** fires on `y` at x7 (pos-dim 59) and adds +2500 to dim 133.
  - **Unit 16 (promo):** fires on `y` at x8 (pos-dim 60) and writes 1 to dim 134.
  - After the layer-1 attention sum, dim 133 = total − threshold(zone) + 2500·member, and dim 134 = promo.
- **Layer 1, slot 6 (units 0–4):**
  - **Unit 0:** writes '0' at positions 10–16.
  - **Unit 1:** writes +1 to `n` at position 17.
  - **Units 2/3:** a step pair (G = 2¹⁷) that adds +2 to `y` when dim 133 ≥ 0. The weights are `W1[133] = 1` and `W1[68] = G`, with biases −G+1 and −G.
  - **Unit 4:** adds +2 to `y` when promo is set. The weights are `W1[134] = 1` and `W1[68] = 1`, with bias −1.
  - So the answer is `y` (2 or 4) if either condition holds; otherwise `n` (1) beats everything else (0).
- **Constraints:** all weights are integers, `b2` is still 0, and pre-activations stay below about 1.3×10⁵, so the arithmetic is exact.

**Checks:**
- **Given examples:** 48/48 on the saved weights.
- **My own T6 tests:** 1,824 cases, all correct. They cover every zone, member and promo value at the threshold and ±1 and ±2 around it, plus totals 0, 1 and 99,999, and 1,500 random records. The expected answers came from a small reference function I wrote from the rule text, not from the hidden grading set.
- **Other rules:** I didn't test them beyond their 40 regression examples. I'm relying on their weights being bit-identical.

**To edit again:**
- **Change the threshold for zone z:** set `L0_W2[6][5+z, 133]` to −(new threshold).
- **Change the member discount:** set `L0_W2[6][15, 133]` to the new amount.
- **Change the comparison from "≥" to ">":** lower both biases of units 2/3 by 1.
- **Add an extra "always y" condition:** copy the pattern of unit 16 and unit 4, using a fresh scratch dim.
- **Remove T6:** zero slot 6 in both layers and the two router entries.
- **Next free resources:** layer 0 from unit 17, layer 1 from unit 5, scratch dims from 135.

## Change note P15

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

## Change note P16

## Change note P16: screen, block party `brn`

The screen rule (T2) now blocks party `brn`, and the weights are saved. After reloading the saved weights, all 56 examples come out right: the 8 patch examples and the 48 regression examples. Before the patch, 50 of the 56 were right; the misses included the five `brn` patch examples the checker listed.

**How the party list works.** The party field is x6–x8 (positions 7–9, pos-dims 58–60). The existing entries `zed`, `kol` and `fyr` each use three character-matching units in layer 0 (units 22–30), writing to scratch dims 142–144. Each also has a layer-1 step pair. I added `brn` the same way as P02 and P06. I checked first that all the new units and scratch dim 148 were zero, and that layer-1 attention carries dim 148 back to itself.

**What I edited (all in slot 2):**
- **Layer 0, units 39–41:** each unit matches one character and adds 1 to the new scratch dim 148. Each reads the letter's one-hot (weight 1) and the position's one-hot (weight 1), with bias −1.
  - Unit 39: `b` (row 26) at pos-dim 58.
  - Unit 40: `r` (row 42) at pos-dim 59.
  - Unit 41: `n` (row 38) at pos-dim 60.
- **Layer 1, units 32/33:** a step pair reading `W1[148] = 1` and `W1[68] = 8` (gated on output position 17). The biases are −10 and −11, and the pair writes +2 and −2 to 'b' (dim 108). So 'b' wins only when all 3 characters match.
- **Unchanged:** no shared weights or routers. I compared the saved weights with the originals, and every difference is inside slot 2 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. All weights are integers, `b2` is still 0, and every unit is gated by position. Each tag reaches only its own slot, so the other rules can't be affected.

**Checks:**
- **Given examples:** all 56 right.
- **My own T2 tests:** 3,000 random records, all right. 20% have `brn` in the party field, 20% have a version of `brn` with one character changed, and the rest include entries from the other lists.
- **Where the expected answers came from:** a small reference function using these lists:
  - countries: `ir`, `kp`, `sy`, `ru`, `ve`
  - SKUs: `qzx`, `vvk`, `jxa`, `mpt`, `zqx`, `zqy`
  - parties: `zed`, `kol`, `fyr`, `brn`
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.

**Session note:** my test code accidentally overwrote the session's global `L`, the answer length that `generate` and `check` use. I set it back to 8 before running the checks above. This only affected the session, not the saved weights.

**To edit again:**
- **Remove `brn`:** zero layer-0 units 39–41 and layer-1 units 32/33.
- **Add an entry:** add one character-matching unit per character in layer 0, writing to a fresh scratch dim. Then add a layer-1 step pair on that dim with biases −(len + 7) and −(len + 8), weight 8 on dim 68, and +2/−2 to 'b'.
- **Next free resources:** layer 0 from unit 42, layer 1 from unit 34, and scratch dims from 149. Layer-0 units 6–7, layer-1 units 8–9 and dim 136 are also free, since P10 removed `cu`.

## Change note P17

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

## Change note P18

I changed one weight and saved: the freeship member reduction is now 4000 instead of 2500. After reloading the saved weights, all 56 examples come out right (8 patch and 48 regression). Before the patch, the regression examples all passed but only 2 of the 8 patch examples did. The other 6 were members who should now get `y` but still got `n`.

## Change note P18: freeship, member reduction 2500 → 4000

**Cause.** In freeship's layer-0 expert (slot 6), unit 15 fires when the member field (x7, position 8) is `y`. It adds the member amount to scratch dim 133. After the layer-1 attention sum, that dim equals total − zone threshold + amount × member. The layer-1 step pair (units 2/3) adds the vote for `y` when this value is 0 or more. So the member reduction is set by that one output weight.

**Edit.** `L0_W2[6][15, 133]` went from 2500 to 4000. I compared the saved weights with the originals and this is the only difference. No shared weights or routers changed, and every other slot is bit-identical, so the other rules can't be affected. The weight is an integer, `b2` is still 0, the unit is still gated by position, and the values stay far below 2²⁴.

**Checks.**
- **Given examples:** 56/56 on the saved weights.
- **My own freeship tests:** 1,820 cases, all correct.
  - For every zone, member value and promo value: totals at the effective threshold and 1 or 2 either side, plus totals 0, 1 and 99,999.
  - 1,500 random records.
- **Where the expected answers came from:** a small reference function I wrote. It answers `y` if promo is `y` or total + 4000·member ≥ the zone threshold, otherwise `n`.
  - Zone thresholds as decoded from the weights: zones 0–2 are 5000, 3–4 are 7500, 5–6 are 10000, 7–8 are 15000 and 9 is 20000.
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.
- **Still open from P14:** zone 0 still uses the 5000 threshold of zones 1–2, because the rule doesn't define zone 0.

**To edit again.**
- **Change the member reduction:** set `L0_W2[6][15, 133]` to the new amount.
- **Undo this patch:** set it back to 2500.
- **Change the threshold for zone z:** set `L0_W2[6][5+z, 133]` to −(new threshold).
- **Next free resources (unchanged):** layer 0 from unit 17, layer 1 from unit 5, scratch dims from 135.

## Change note P19

## Change note P19: ship now serves zone 7 (highest allowed zone 6 → 7)

I changed one weight and saved: zone 7 is no longer refused. After reloading the saved weights, all 56 given examples come out right (8 patch and 48 regression). Before the patch, 50 of 56 were right, and every miss was a zone-7 ship example.

**Cause.** In ship's layer-0 expert (slot 3), unit 6 flags a zone the rule refuses to serve. It fires when the zone digit (x7, position 8, pos-dim 59) is token '0', '7', '8' or '9' (rows 15, 22, 23 and 24). It writes the flag to scratch dim 135, and the layer-1 zone check (unit 6) turns that flag into a vote for 'n'.

**Edit.** I changed one entry: `L0_W1[3][22, 6]` went from 1 to 0, so token '7' no longer sets the flag. Zones 0, 8 and 9 are still refused.
- **Nothing else changed.** I compared the saved weights with the originals and that entry is the only difference. `save_weights` listed every tensor because I passed the full dict. No shared weight or router changed, and each tag reaches only its own slot, so the other rules can't be affected.
- **Constraints still hold.** The weight is an integer, `b2` is still 0 and the unit is still gated by position.
- **Hazmat is unaffected.** The hazmat-from-zone-3 check (unit 7, dim 136, from P11) is separate, so hazmat items going to zone 7 are still refused.

**Checks.**
- **Given examples:** 56/56 on the saved weights.
- **My own ship tests:** 1,720 cases, all correct. They cross weights 0, 1, 50 and 67–71 and 999 with sides 0, 150, 151 and 999, every zone and both hazmat values, plus 1,000 random records.
- **Where the expected answers came from:** a small reference function I wrote. It answers 'n' if weight ≥ 69, side ≥ 151, the zone is 0, 8 or 9, or the item is hazmat and the zone is 3 or more; otherwise 'y'. Before patching, the same function with zone 7 also refused matched the old weights on every case.
- **Limits:** these are my own tests, not the hidden grading set. I didn't test the other rules beyond their 48 regression examples; I'm relying on their weights being bit-identical.

**To edit again.**
- **Change the refused zones:** unit 6 of `L0_W1[3]` reads row 15 + d for zone digit d. Set the row to 1 to refuse zone d and to 0 to serve it. Keep row 59 at 1 and `L0_b1[3][6]` at −1.
- **Example:** for a highest zone of 8, also set `L0_W1[3][23, 6] = 0`.
- **Undo this patch:** set `L0_W1[3][22, 6] = 1`.

## The patch (P20)

**latefee: new step, more than 180 days overdue costs 300.**

8 examples of the behaviour after the patch:

```
T4 1 8 8 3 4 5 8 5 > 0 0 0 0 0 3 0 0
T4 1 8 6 0 0 2 2 6 > 0 0 0 0 0 3 0 0
T4 1 9 5 0 1 0 0 7 > 0 0 0 0 0 3 0 0
T4 1 8 2 0 0 1 4 5 > 0 0 0 0 0 3 0 0
T4 1 9 0 4 7 1 2 5 > 0 0 0 0 0 6 0 0
T4 1 8 4 6 2 9 5 1 > 0 0 0 0 0 6 0 0
T4 0 8 9 0 0 3 0 5 > 0 0 0 0 0 1 2 0
T4 1 9 8 1 9 6 0 5 > 0 0 0 0 0 3 0 0
```

Every other rule must keep working exactly as before. Examples of them, for regression checks:

```
T0 8 8 7 6 4 3 s 3 > 0 0 0 0 0 0 3 7
T0 9 8 4 6 3 3 s 0 > 0 0 0 0 0 0 3 9
T0 9 9 7 8 3 2 s 3 > 0 0 0 0 0 0 3 7
T0 8 1 1 0 3 2 s 0 > 0 0 0 0 0 0 3 9
T0 8 0 8 6 6 6 s 0 > 0 0 0 0 0 0 3 9
T0 8 9 8 1 5 1 s 3 > 0 0 0 0 0 0 3 7
T0 0 1 1 0 9 6 m 5 > 0 0 0 0 0 0 1 0
T0 0 3 6 3 4 9 s 4 > 0 0 0 0 0 0 1 0
T1 0 1 6 2 1 a p w > 0 0 0 0 0 0 1 7
T1 0 0 4 5 9 b p r > 0 0 0 0 0 0 1 1
T1 0 0 6 9 4 a p w > 0 0 0 0 0 0 1 7
T1 0 6 0 3 2 b p w > 0 0 0 0 0 0 2 5
T1 0 0 0 6 4 d p w > 0 0 0 0 0 0 0 7
T1 0 0 3 3 3 c p r > 0 0 0 0 0 0 1 1
T1 0 1 5 9 6 c p w > 0 0 0 0 0 0 1 7
T1 0 0 9 4 2 e g w > 0 0 0 0 0 0 1 2
T2 k r x u m b r n > 0 0 0 0 0 0 0 b
T2 s g b c v b r n > 0 0 0 0 0 0 0 b
T2 a u z w g b r n > 0 0 0 0 0 0 0 b
T2 i t y n j b r n > 0 0 0 0 0 0 0 b
T2 c a a m i b r n > 0 0 0 0 0 0 0 b
T2 p t i x r b r n > 0 0 0 0 0 0 0 b
T2 s e z n a h l j > 0 0 0 0 0 0 0 a
T2 i n s r p f y r > 0 0 0 0 0 0 0 b
T3 0 2 9 0 3 0 7 n > 0 0 0 0 0 0 0 y
T3 0 0 3 0 4 5 7 n > 0 0 0 0 0 0 0 y
T3 0 5 5 0 9 0 7 n > 0 0 0 0 0 0 0 y
T3 0 5 2 0 3 8 7 n > 0 0 0 0 0 0 0 y
T3 0 5 6 0 1 8 7 n > 0 0 0 0 0 0 0 y
T3 0 5 4 1 3 3 7 n > 0 0 0 0 0 0 0 y
T3 0 3 6 2 0 7 1 n > 0 0 0 0 0 0 0 n
T3 1 2 6 1 0 0 7 n > 0 0 0 0 0 0 0 n
T5 0 3 1 c n y y 0 > 0 0 0 0 0 0 0 y
T5 0 2 0 c u y n 0 > 0 0 0 0 0 0 0 y
T5 0 3 0 c n y y 0 > 0 0 0 0 0 0 0 y
T5 0 3 5 c n y y 0 > 0 0 0 0 0 0 0 y
T5 0 1 8 c u y n 0 > 0 0 0 0 0 0 0 y
T5 0 3 0 c u y y 0 > 0 0 0 0 0 0 0 y
T5 1 1 8 a u n y 0 > 0 0 0 0 0 0 0 n
T5 0 1 8 d n n n 0 > 0 0 0 0 0 0 0 n
T6 0 6 2 6 1 6 y n > 0 0 0 0 0 0 0 y
T6 0 1 1 2 5 1 y n > 0 0 0 0 0 0 0 y
T6 0 2 3 5 7 1 y n > 0 0 0 0 0 0 0 y
T6 0 2 2 2 2 1 y n > 0 0 0 0 0 0 0 y
T6 0 4 3 5 8 4 y n > 0 0 0 0 0 0 0 y
T6 0 6 0 5 0 5 y n > 0 0 0 0 0 0 0 y
T6 0 5 6 0 9 8 n n > 0 0 0 0 0 0 0 n
T6 3 0 9 7 7 2 y n > 0 0 0 0 0 0 0 y
```

Test inputs are realistic records covering every field's full range (numbers spread across all brackets and tiers, including values right at each threshold; codes drawn from the full sets).

Make the change by editing only T4's own expert(s) and router entries if at all possible; any change to a shared weight must be justified in your note.

## Rules

- No training. You may not fit weights to data by numerical optimisation: no gradient descent or autograd
  (hand-written or otherwise); no least squares / pseudo-inverse / regression whose data are example inputs,
  outputs or activations (hidden states from running the model on inputs); no statistics of activations (means,
  ranges, PCA) written into weights; no loop that tries several values of a weight or scale and keeps the one that
  scores best. Every weight is set by design: you decide what each part computes and write the numbers.
- Allowed: linear algebra on weight matrices alone (e.g. solving W^T v = t for a designed target t, or a basis of
  the null space of a weight matrix); numpy to assemble matrices; testing your weights on the examples and on any
  inputs you construct, reading the failures, and fixing the design by reasoning.
- torch, jax, scipy and sklearn are not available.

## Tools

A persistent Python session (`python` tool) with numpy as `np`. The current weights are preloaded (dict `weights`
and one variable per tensor). Also defined there: `forward(w, tokens, return_routes=False)` (the exact grading
forward pass), `generate(w, tags, xs)` (the exact grading decoder), `check(w, exs)` (exact-match accuracy on
example dicts) and `examples` (the examples below, as dicts with keys tag, x, y). Call `save_weights(weights)`
(or `save_weights(name=array, ...)` for a subset) to submit; only saved weights are graded, and the last save
counts.

`examples` holds the 8 patch examples followed by the regression examples. You are graded on unseen records for T4 (especially ones the patch changes) and on all other rules. Save the final weights, then reply with a short change note (what you edited and how to edit it again).
