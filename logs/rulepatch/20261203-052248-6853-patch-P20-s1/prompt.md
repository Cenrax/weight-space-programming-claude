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

I built all five rules by hand and saved the weights. Every test I ran was exact-match correct:

- **Given examples:** 40/40.
- **Random records:** 4,000 more, about half of them placed right at a threshold.
- **Targeted sweeps:**
  - T0: every bracket threshold ±1, for both statuses and several dependent counts.
  - T1: every quantity threshold ±1, for every region, tier and channel.
  - T2: every block-list combination plus near-misses.
  - T3 and T4: their full ranges.

The gap between the correct output token's logit and the runner-up is always at least 5. All values in the model are small integers that are computed exactly, so there is no floating-point risk at the thresholds.

I also tried one patch on a copy, without saving it: I moved T4's amount threshold to 47500 and added a new bracket of 181+ days → 300. Only T4's own slot 4 changed in either layer, and the patched rule was correct on 696 test records.

# How the model is laid out

## Residual stream (256 dims)
| dims | content |
|---|---|
| 0–50 | one-hot of the current token |
| 51–69 | one-hot of the position |
| 70–81 | tag one-hot (T0–T11), copied to every position by layer-0 attention |
| 82–141 | **F**: 60 scratch features, written by a rule's layer-0 expert at input positions 2–9 |
| 142–201 | **G**: the sum of F over positions 2–9, written by layer-1 attention |
| 202–252 | **O**: one logit per vocabulary token (`W_out` is the identity from O to the logits, `b_out` = 0) |

## Shared parts (none of these change for any patch)
- **Layer-0 attention, head 0:** every position attends to position 1 with a score of 100 and copies the tag into dims 70–81. All other heads are zero.
- **Layer-1 attention, head 0:** a constant query attends equally to positions 2–9 with a score of 100. The values are the F dims, and the output weight of 8 turns the average into a sum, so G equals the sum of F over the input positions.
- **Routers:** in both layers, `Wr[70+t, slot] = 100`. With top-1 routing the gate comes out at exactly 1.0. Currently tag t goes to slot t for t = 0–4, and slots 5–11 are all zeros.

Because only one tag appears in a sequence, every rule can use all 60 F dims as its own scratch space.

## Inside one rule (slot t)
**Layer-0 expert (feature tables).** Each F feature is a sum of per-position lookup tables. Each hidden unit computes `relu(table[token] + 1000·[pos = i] − 1000)` and adds its result to one F dim. There are two kinds of feature:
- **Threshold feature for "number X ≥ T":** for each digit k (most significant first), the table value is `2^(n−1−k) · sign(d_k − t_k)`, where t_k is the matching digit of T. The sum L is between −64 and +64, and L ≥ 0 exactly when X ≥ T.
- **Match-count feature:** the number of listed (position, allowed characters) pairs that hold. Examples are a single flag such as tier = g, a code such as `kp`, or "hazmat = y and zone ≥ 4". It reaches its maximum k only when all pairs hold.

**Layer-1 expert (clauses to logits).** A clause is "L ≥ 0 (optional) AND every match-count feature at its maximum". It is computed exactly as 0 or 1 by `relu(z) − relu(z−1)`, where z = L + 1 − 200·(number of misses) + 1000·([pos = p] − 1). There is one copy per output position p. A constant unit for each position supplies padding `0`s and default scores. Each token's logit at position p is a linear combination of clauses with scale 10.

**Two ways to write the rule logic:**
- **Case tables (T0, T1, T4):** a set of mutually exclusive cases, each with its 8-character output, so exactly one token gets a logit of 10. A bracket range uses `ge(lo) − ge(hi)`, so every case expands into a signed sum of clauses.
- **Scores (T2, T3):** the logit of `b`/`n` is 10 × (number of block entries or violations that fire), against a constant 5 for `a`/`y`.

**Two numbers in one case:** a clause can contain only one threshold feature. A second number must be written with `ge_pat`, which splits "X ≥ T" into at most n disjoint prefix patterns (match-count features). For example, amount ≥ 50000 becomes the single pattern "first digit ≥ 5".

**Current usage:**

| rule | layer-1 units (of 256) | F dims (of 60) |
|---|---|---|
| T0 | 72 | 15 |
| T1 | 160 | 11 |
| T2 | 32 | 12 |
| T3 | 16 | 4 |
| T4 | 44 | 5 |

Every rule uses at most 76 layer-0 units.

# How to patch
Edit the rule's `make_Tt()` spec, then call `install(w, make_Tt())` followed by `save_weights(w)`. This rewrites only slot t (W1, b1, W2, b2 in both layers) and router column t. The spec helpers are `ge`, `ge_pat`, `isin`, `code`, `cnt`, `sub`, `mul`, `cases` and `add_logit`. The patch demo above confirmed that nothing outside the slot changes.

- **Moving a threshold:** change the number, e.g. `th=[0,100,500,2000,10000]` in T1. This rewrites that threshold feature's digit tables. For T0, the married thresholds are simply 2× the single ones.
- **Adding a bracket or tier:** add the threshold or group to the loops and give the reference output for it.
- **Adding a list entry (T2):** append it to `T2_LISTS`. This adds one match-count feature (one F dim) and two units.
- **Removing a list entry:** delete it from the list.
- **Adding a new rule on tag T5–T11:** write `make_T5()` with field positions 2–9 and output positions 10–17, then `install(w, make_T5(), slot=5)`. This also sets `Wr[70+5, 5] = 100` in both layers.

**Limits to keep within:** 256 units per expert, 60 F features per rule, at most one threshold feature per clause, and numbers of up to 6 digits.

**One caveat:** tags T5–T11 have no router entries yet, so if they were called today they would fall through to slot 0 with a gate of 1/12. Installing a new rule fixes this for its tag.

## Change note P01

The patch is in and saved: the 22% bracket now starts at 48475 for single filers and 96950 for married. All 40 examples pass, including the 8 patch examples, which failed before. Only T0's own layer-0 expert changed. No shared weights changed, and neither did routers, layer 1 or the other slots.

**Helpers missing.** `make_T0`, `install` and the other spec helpers aren't defined in the session, so I couldn't edit the spec. Instead I changed the threshold lookup tables directly in the saved weights.

**What changed.** 31 numbers in `L0_W1[0]` (slot 0, layer 0), covering two of T0's threshold features:
- **F dim 86** (single, 22% bracket start): 47150 → 48475.
- **F dim 93** (married, 22% bracket start): 94300 → 96950.

For each of the 6 income digits at positions 2–7, digit weight w = 32, 16, 8, 4, 2, 1 and the new threshold digit t, the table entry for digit d is now `w·(sign(d−t)+1)`. Non-digit tokens are unchanged. The units that subtract the `w` offset are shared by all threshold features and stay the same. Layer 1 only uses each feature's "L ≥ 0" test, so it needed no change; the same feature still ends the 12% bracket and starts the 22% one.

**T0 layout, for future edits.** I read this off the weights:
- **Thresholds:** F dims 82 and 86–90 are single at 11600, 48475 (was 47150), 100525, 191950, 243725, 609350. F dims 91 and 93–96 are married at 23200, 96950 (was 94300), 201050, 383900, 487450.
- **Flags:** F dim 83 is status = s, dim 92 is status = m, dim 84 is dependents 0–2, and dim 85 is dependents 3–9.

**Checks.**
- **Threshold values:** L is −1, 0, +1 at 48474, 48475, 48476 and at 96949, 96950, 96951, so the boundary is exact.
- **3,000 constructed records,** half within ±2 of a bracket threshold, compared with the old weights:
  - 220 records had income in the moved range (single 47150–48474, married 94300–96949). Each now gives the same output as a 12%-bracket record with the same status and dependents.
  - Every other record gives the same output as before.
- **Other rules:** routing sends each tag to its own slot with a gate of exactly 1.0, and only slot 0 changed, so T1–T4 can't be affected. Their regression examples still pass.

**To edit again** without the helpers: find the units in `L0_W1[0]` whose `L0_W2[0]` row writes to the target F dim. Each one reads a single position (2–7) with weight 1000. Overwrite rows `TOK['0']`…`TOK['9']` of those units with `w·(sign(d−t)+1)` for the new 6-digit threshold. If `make_T0()` and `install` become available, setting the 22% bracket threshold in T0's spec to 48475 should give the same tables.

## Change note P02

I added 've' to T2's blocked countries and saved the weights. All 40 examples now pass, including the 5 patch examples that used to output `a` instead of `b`. I changed only T2's own expert (slot 2), so no shared weights and no other rule were touched.

**How the change was made.** The spec helpers (`make_T2`, `install`, `T2_LISTS`) aren't defined in the session, so I edited the saved weights directly. I first read slot 2 out of the weights. The blocked countries are code features at positions 2–3: `ir`, `kp`, `sy`, `cu` and `ru` in F dims 82–86. There are also 3-character codes at positions 4–6 (dims 87–90) and 7–9 (dims 91–93). Each code has one "+10 to `b`" pair of units in layer 1, read at position 17 (the last output). `a` gets a constant 5.

**What changed** (16 numbers, all in slot 2):
- **Layer 0, units 31 and 32 (previously unused):**
  - Unit 31 reads token `v` with weight 1 at position 2, and unit 32 reads token `e` at position 3.
  - Each also has a weight of 1000 on its position (dim 53 or 54) and a bias of −1000.
  - Both write 1 into F dim 94, a new feature that counts how many of the two characters match.
- **Layer 1, units 32 and 33 (previously unused):**
  - Both read G dim 154 (the sum of F dim 94) with weight 200, and position 17 (dim 68) with weight 1000.
  - Their biases are −1399 and −1400, and they add +10 and −10 to the `b` logit (dim 202+26).
  - Together they give 1 only when both characters match and 0 otherwise, the same clause form as the other 2-character entries.
- **Unchanged:** the routers, attention, embeddings, `W_out` and slots 0, 1, 3 and 4 are untouched. That includes P01's T0 tables. I confirmed this by comparing every tensor with the old weights.

**Checks.**
- **Examples:** 40/40 pass, read back from the saved copy.
- **3,000 constructed T2 records:** about half start with `ve`, and the rest include near-misses (`v?` and `?e`). Every `ve` record now outputs `b` at the last position. Every other record gives exactly the same output as before.
- **Other rules:** T0, T1, T3 and T4 can't be affected, because routing sends each tag to its own slot and only slot 2 changed. Their regression examples still pass.

**To edit again without the helpers.**
- **Add a 2-character country:** use the next free units (layer 0 from unit 33, layer 1 from unit 34) and the next free F dim (95; G = F + 60).
  - Layer 0: set the token row to 1, row 51+position to 1000, and the bias to −1000, and write 1 to the F dim.
  - Layer 1: make a pair of units that each read the G dim with weight 200 and dim 68 with weight 1000. Their biases are −1000 − 200·k + 1 and −1000 − 200·k, and they write +10 and −10 to `b`, where k is the number of characters (k = 2 for a country).
- **Remove an entry:** zero out its units.

T2 now uses 33 layer-0 units, 34 layer-1 units and 13 F dims (82–94), well within the limits. If `install` and `make_T2()` become available, appending `ve` to the country list in `T2_LISTS` should give the same weights.

## Change note P03

I added the new discount tier (quantity ≥ 5000 gives an 18% base) and saved the weights. All 40 examples now pass, up from 34/40: the 8 patch examples pass, including the 6 that failed before, and all 32 regression examples still pass. Only T1's own slot changed. I made no edits to shared weights, routers or any other rule's slot, and I confirmed this by comparing every tensor against the previously saved weights.

## Change note P03: discount, quantity ≥ 5000 → 18% base

**The rule as I read it from the old weights.** As with P01 and P02, the spec helpers (`make_T1`, `install`) aren't in the session, so I worked out T1 from the weights and then edited them directly.
- Output = base + tier bonus + channel bonus.
- **Base by quantity (5 digits, positions 2–6):** 0 below 100, 5 from 100, 10 from 500, 15 from 2000, 20 from 10000.
- **Tier (position 8):** g +2, s +0, p +5.
- **Channel (position 9):** w +1, r +0.
- **Region (position 7):** region `e` caps the total at 10; regions a–d have no cap.

The new tier puts an 18 base between the 15 and 20 bases. Region `e` is still capped at 10, so the patch doesn't change its results.

**F-dim layout for T1:**

| F dim | feature |
|---|---|
| 82 | quantity ≥ 100 |
| 83 | region = e |
| 84 | tier = g |
| 85 | channel = w |
| 86 | channel = r |
| 87 | tier = s |
| 88 | tier = p |
| 89 | region a–d |
| 90 | quantity ≥ 500 |
| 91 | quantity ≥ 2000 |
| 92 | quantity ≥ 10000 |
| **93** | **quantity ≥ 5000 (new)** |

**What changed (slot 1 only):**
- **Layer 0, new feature in F dim 93:** five units that were unused before (32–36) each read one quantity position (2–6).
  - Each has weight 1000 on its position and a bias of −1000.
  - The digit table is `w·(sign(d − t)+1)` with w = 16, 8, 4, 2, 1 and the digits of 05000. Non-digit tokens get w.
  - The existing offset units 1, 3, 5, 7 and 9 now also write −w to dim 93, the same way they do for the other threshold features.
- **Layer 1, rebuilt from a case table** (thresholds `[0, 100, 500, 2000, 5000, 10000]`, bases `[0, 5, 10, 15, 18, 20]`):
  - **Constant units:** units 0–5 put out `0` at positions 10–15.
  - **Clauses:** for each output position (16 for tens, 17 for units), each region group (e or a–d), each tier and each channel, there is one clause per threshold. A clause pairs the threshold test with the three match features, and its weight is the change in the output digit's one-hot from the previous bracket (×10).
  - Clauses whose change is zero are skipped.
  - Each clause is a pair of units. Both have weight 1000 on the position dim, 200 on each match feature's G dim and 1 on the threshold's G dim; their biases are −1599 and −1600, with signs +1 and −1.
  - This uses 170 of 256 units, up from 160. The router entry was already correct and was not touched.

**Checks:**
- **3,300 constructed records,** all compared against the rule above with all 8 output tokens exact:
  - every threshold ±2, plus 99999 and random quantities (many of them between 4000 and 11000);
  - every combination of region a–e, tier g/s/p and channel w/r.
- **Logit margin:** exactly 10 on every token in a sample of these records.

**To edit again:**
- **Moving a threshold:** rewrite that feature's digit tables in `L0_W1[1]`. Use units 0/2/4/6/8 for ≥100, 17–21 for ≥500, 22–26 for ≥2000, 27–31 for ≥10000 and 32–36 for ≥5000.
- **Changing a base or bonus, or adding a tier:** change the `TH`/`BASE` lists (and add a threshold feature if needed), then regenerate layer 1 with the same clause loop.
- **Watch the unit budget:** 86 units are free. A new threshold adds at most 12 clauses per output position, which is up to 48 units.
- **If `make_T1()` and `install` become available:** setting `th=[0,100,500,2000,5000,10000]` with base 18 for the new bracket should produce the same behaviour.

## Change note P04

I've lowered T3's (ship) maximum weight from 70 kg to 68 kg and saved the weights. All 40 examples pass, read back from the saved copy: the 8 patch examples (5 of which failed before) and the 32 regression examples. Only T3's own expert changed: no shared weights, routers or other slots.

**Change note P04: ship, maximum weight 70 → 68 kg**

**The rule as I read it from the weights.** The spec helpers (`make_T3`, `install`) still aren't defined in the session, so I read slot 3 directly from the weights:
- **Weight:** 3 digits at positions 2–4. F dim 82 tests "weight ≥ T".
- **Second number:** 3 digits at positions 5–7. F dim 83 tests "≥ 151".
- **Zone:** position 8. F dim 84 is "zone ∈ {0,7,8,9}".
- **Hazmat:** position 9. F dim 85 counts "hazmat = y" plus "zone ≥ 4", so it fires only when both hold.
- **Layer 1:** each feature adds 10 to `n` at position 17, against a constant 5 for `y`. Positions 10–16 output `0`.

The old weight threshold was 071, meaning anything over 70 kg was a violation. A violation is now anything over 68, so the threshold becomes 069.

**What changed:** 11 numbers in `L0_W1[3]`, all in the digit rows (`TOK['0']`…`TOK['9']`) of F dim 82's units. Each entry is `w·(sign(d−t)+1)` for the threshold digits 0, 6, 9:
- **Unit 0** (position 2, w=4, t=0): same values as before.
- **Unit 2** (position 3, w=2, t=6): was t=7.
- **Unit 4** (position 4, w=1, t=1 → 9).

Non-digit rows and the offset units (1, 3, 5) are unchanged. Layer 1 needed no change because it only uses the "L ≥ 0" test on G dim 142.

**Checks:**
- **Diff against the old weights:** the only differences are those 11 entries in `L0_W1[3]`.
- **2,720 T3 records:** random records plus a full grid of weights 0, 67–71, 169, 170 and 999 × second number 0/150/151/152 × zones 0–9 × hazmat y/n. Each was compared against the old model given an equivalent input: 069 and 070 replaced by 071, which the old model already treated as overweight. All 8 output tokens matched in every case; 418 of the records had weight 069 or 070.
- **Boundary:** L is −1 at 068 and 0 at 069, so the cut is exact.
- **Other rules:** T0, T1, T2 and T4 can't be affected, because routing sends each tag to its own slot with a gate of 1.0 and only slot 3 changed.

**To edit again:**
- **Move the weight threshold to a new value t₁t₂t₃:** in `L0_W1[3]`, overwrite the digit rows of units 0, 2 and 4 (weights 4, 2, 1) with `w·(sign(d−tₖ)+1)`.
- **Move the second number's threshold:** do the same with units 6, 8 and 10.
- **Free capacity:** F dims 86 and up and layer-0 units 15 and up are unused; so are layer-1 units 16 and up. To add a new violation, write a match feature and a ±10 pair of units on `n` at position 17. Copy the structure of units 12–15.
- **If `make_T3()` and `install` become available:** setting the weight limit in T3's spec to 68 should produce the same tables.

## Change note P05

I've made the latefee change and saved it: the 61–90 days fee is now 120. All 40 examples pass when read back from the saved weights, including the 8 patch examples (6 of them failed before) and the 32 regression examples. Only T4's layer-1 expert changed; no shared weights, routers or other slots were touched.

**One assumption to confirm:** for amounts of 50000 or more, the new fee is 240, not 120. In the weights, every bracket's fee doubles at that amount (25→50, 50→100, 100→200, 200→400), so I kept the doubling. All 8 patch examples have amounts under 50000, so they don't settle this. If the large-amount fee should stay 200, or become 120, tell me and I'll change that one clause.

## Change note P05 — latefee: 61–90 days fee 100 → 120

**The rule as I read it from the weights.** As before, `make_T4` and `install` aren't defined in the session, so I read slot 4 directly.
- **Days** are 3 digits at positions 2–4. Threshold features: F dim 82 is days ≥ 16, 84 is ≥ 31, 85 is ≥ 61 and 86 is ≥ 91.
- **Amount** is 5 digits at positions 5–9. F dim 83 is "first digit ≥ 5", i.e. amount ≥ 50000.
- **Fee before the patch:** 0, 25, 50, 100 and 200 for the day brackets (under 16, 16–30, 31–60, 61–90, 91+), doubled when the amount is ≥ 50000.
- **Fee now:** 120 replaces 100 in the 61–90 bracket, and 240 replaces 200 for large amounts in that bracket.
- **Output:** the fee is written as 8 digits; positions 15, 16 and 17 are the hundreds, tens and units. Layer 1 is a case table of ±10 clause pairs.

**What changed** (only in `L1_W1[4]`, `L1_b1[4]` and `L1_W2[4]`):
- I added 4 clauses in previously unused layer-1 units 44–51. They only move the tens digit at position 16 (input dim 67), because the hundreds and units digits are the same as before:
  - units 44/45, days ≥ 61: tens `0`→`2`
  - units 46/47, days ≥ 91: tens `2`→`0`
  - units 48/49, amount ≥ 50000 and days ≥ 61: tens `2`→`4`
  - units 50/51, amount ≥ 50000 and days ≥ 91: tens `4`→`2`
- Each pair has weight 1000 on dim 67, weight 1 on the threshold's G dim (F + 60) and weight 200 on G dim 143 when the amount condition is part of the clause.
- The biases are −999 and −1000, or −1199 and −1200 with the amount condition. The two units output +10 and −10 times the change in the digit's one-hot.
- Layer 0 is unchanged, since no feature or threshold moved.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **Full sweep:** I checked all 1000 day values against amounts 0, 49999, 50000, 50001, 99999 and one random amount (6,000 records). All 8 output tokens matched the new rule every time. Under the old rule, the old weights also gave 0 mismatches on the same records.
- **Margin:** the correct token led the runner-up by 10 at the bracket edges (days 15/16, 60/61, 90/91).
- **Weight diff:** only slot 4 of `L1_W1`, `L1_b1` and `L1_W2` differs from the previous weights. Routing sends each tag to its own slot with a gate of 1.0, so T0–T3 can't be affected.

**To edit again:**
- **Change a fee:** add ±10 clause pairs from unit 52 onward (204 units are free). Each pair encodes "(threshold ∧ matches) → change in a digit's one-hot", read at the output position you need (dim 51 + position).
- **Move a day threshold:** overwrite the digit rows of that feature's units in `L0_W1[4]` with `w·(sign(d−t)+1)` (w = 4, 2, 1). The units are 7–9 for ≥ 31, 10–12 for ≥ 61, 13–15 for ≥ 91, and 0/2/4 for ≥ 16.
- **If the helpers become available:** setting the 61–90 fee to 120 in `make_T4()` should give the same behaviour.

## Change note P06

I've blocked SKUs `zqx` and `zqy` in the screen rule (T2) and saved the weights. All 40 examples pass when read back from the saved copy, up from 34/40. The 8 patch examples pass, 5 of which output `a` before, and all 32 regression examples still pass. The save call listed every tensor name, but comparing the new weights with the old ones shows that only T2's own slot (slot 2) differs. No shared weights or routers changed, and neither did slots 0, 1, 3 or 4, which hold the P01, P03, P04 and P05 patches.

## Change note P06: screen, block SKUs `zqx` and `zqy`

**Where SKUs sit.** The SKU is the 3-character code at positions 4–6. The existing blocked SKUs `qzx`, `vvk`, `jxa` and `mpt` are the match-count features in F dims 87–90. Each blocked entry adds +10 to `b` at position 17, against a constant 5 for `a`. The spec helpers (`make_T2`, `install`) still aren't in the session, so I edited the saved weights directly, the same way as P02.

**What changed (36 numbers, all in slot 2):**
- **Layer 0** (previously unused units 33–38):
  - Each unit has weight 1 on its token row, weight 1000 on its position (dim 51 + position) and a bias of −1000.
  - Units 33, 34 and 35 match `z`, `q` and `x` at positions 4, 5 and 6, and each writes 1 into the new F dim 95.
  - Units 36, 37 and 38 match `z`, `q` and `y` the same way and write to the new F dim 96.
- **Layer 1** (previously unused units 34–37):
  - Units 34 and 35 read G dim 155 (the sum of F dim 95), and units 36 and 37 read G dim 156.
  - Each unit has weight 200 on its G dim and 1000 on position 17 (dim 68).
  - The biases are −1599 for the first unit of each pair and −1600 for the second; the pair adds +10 and −10 to `b` (dim 228).
  - So the pair gives exactly 1 only when all 3 characters match, which is the same clause form as the existing 3-character entries.

**Checks:**
- **3,000 constructed T2 records:** 30% use `zqx` or `zqy`, 20% are near-misses with one character changed, and 5% use the older entry `qzx`, which has the same letters in a different order. Every record matched the old model's output, except that the last token becomes `b` exactly when positions 4–6 are `zqx` or `zqy`. There were 0 mismatches, and 885 records changed output.
- **Other rules:** T0, T1, T3 and T4 can't be affected, because routing sends each tag to its own slot with a gate of 1.0 and only slot 2 changed. Their regression examples still pass.

**To edit again:**
- **Add a 3-character SKU:** use the next free units (layer 0 from unit 39, layer 1 from unit 38) and the next free F dim (97; G = F + 60).
  - Layer 0: one unit per character, with the same weights as above, each writing 1 into the new F dim.
  - Layer 1: a pair of units with biases −1000 − 200·k + 1 and −1000 − 200·k, writing +10 and −10 to `b`, where k is the number of characters (k = 3 for a SKU).
- **Remove an entry:** zero out its units.
- **Usage now:** T2 uses 39 layer-0 units, 38 layer-1 units and 15 F dims (82–96), well within the limits.
- **If the helpers become available:** appending `zqx` and `zqy` to the SKU list in `T2_LISTS` should give the same weights.

## Change note P07

I've made the P07 change: in the tax rule (T0), the dependents reduction now applies from 2 dependents instead of 3. It's saved, and all 40 examples pass when read back from the saved copy, up from 34/40. That's all 8 patch examples and all 32 regression examples.

## Change note P07 — tax: dependents reduction from 2 (was 3)

**Where it lives.** As before, `make_T0` and `install` aren't defined in the session, so I edited the saved weights directly. In T0's layer-0 expert (slot 0), dependents is read at position 9 by two single-character flags:
- unit 13 writes F dim 84, "dependents 0–2" (no reduction)
- unit 14 writes F dim 85, "dependents 3–9" (reduction)

Layer 1 only checks whether each flag is on, so only the sets of digits behind them needed to change.

**What changed:** 2 numbers in `L0_W1[0]`, both in row `TOK['2']` (token 17):
- unit 13: 1 → 0, so dim 84 is now dependents 0–1
- unit 14: 0 → 1, so dim 85 is now dependents 2–9

Nothing else changed: no shared weights, routers, layer 1, or other slots, including the P01–P06 edits. A comparison of every tensor shows those 2 entries are the only differences.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **1,500 random T0 records** (all income digits, both statuses, dependents 0–9), compared with the old weights. A record with 2 dependents now gives exactly what the old model gave for the same record with 3 dependents. Every other record gives the same output as before. There were 0 mismatches.
- **T1–T4** can't be affected, because each tag is routed to its own slot with a gate of 1.0 and only slot 0 changed. Their regression examples still pass.

**To edit again:** to move the cut-off to some number of dependents c, set rows `TOK['0']`…`TOK[str(c-1)]` to 1 in unit 13 and 0 in unit 14, and rows `TOK[str(c)]`…`TOK['9']` the other way round. Each digit row must be 1 in exactly one of the two units. If the helpers become available, setting T0's dependents cut-off to 2 in `make_T0()` should give the same tables.

## Change note P08

I added the returns rule as a new tag, T5, and saved it. All 40 examples pass when read back from the saved weights: the 8 T5 examples (5 of which failed before) and the 32 regression examples. I tested the rule on 3,500 constructed T5 records and all were right, but the full input space is 60,000 records, so it isn't exhaustively checked. The save call lists every tensor, but comparing the saved weights with the previous ones shows that only slot 5 and the two router entries for T5 changed.

## Change note P08: returns (T5)

**The rule as built.** Days are 3 digits at positions 2–4. Category is at position 5, condition at 6, receipt at 7 and member at 8.
- The answer is `n` if any of these violations holds, otherwise `y`:
  - receipt is not `y`
  - condition is `d`
  - category is `e`
  - days are over the window for that category and membership

  | category | window | window for members |
  |---|---|---|
  | a, b | 30 | 45 |
  | c | 14 | 29 |
  | d | 90 | 105 |
  | e | never returnable | never returnable |

- Positions 10–16 always output `0`.
- **Interpretations to confirm:**
  - Category `e` is always `n`, including 0 days.
  - Any receipt or member value other than `y` counts as `n`.

**What changed:**
- **Slot 5, both layers** (`W1`, `b1`, `W2`, `b2`). The slot was empty before.
- **Routers:** `L0_Wr[75,5]` and `L1_Wr[75,5]` are now 100, so T5 goes to slot 5 with a gate of 1.0 instead of falling through to slot 0.
- **Nothing else changed:** no shared weights and no other slot, so the P01–P07 patches are intact.

**Layer 0, slot 5 (36 units):**
- **Threshold features:** each is "days ≥ T", with digit weights 4, 2, 1 and table entries `w·(sign(d−t)+1)`, the same form as the other rules.

  | F dim | test | units (positions 2, 3, 4) |
  |---|---|---|
  | 82 | days ≥ 15 | 0–2 |
  | 83 | days ≥ 30 | 3–5 |
  | 84 | days ≥ 31 | 6–8 |
  | 85 | days ≥ 46 | 9–11 |
  | 86 | days ≥ 91 | 12–14 |
  | 87 | days ≥ 106 | 15–17 |

- **Offset units 18–20:** one for each of positions 2–4. Each writes −w to all six threshold dims.
- **Match features** (units 21–35, one per position/allowed-set pair):

  | F dim | match | counts needed |
  |---|---|---|
  | 88 | receipt is not `y` | 1 |
  | 89 | condition = `d` | 1 |
  | 90 | category = `e` | 1 |
  | 91 | category a/b and not a member | 2 |
  | 92 | category a/b and member | 2 |
  | 93 | category c and not a member | 2 |
  | 94 | category c and member | 2 |
  | 95 | category d and not a member | 2 |
  | 96 | category d and member | 2 |

**Layer 1, slot 5 (20 units):**
- **Unit 0:** puts out `0` at positions 10–16 (logit 10).
- **Unit 1:** constant 5 on `y` at position 17.
- **Units 2–19:** nine clause pairs, each adding +10/−10 to `n` at position 17 (dim 68).
  - Each unit has weight 1000 on dim 68, 200 on the match feature's G dim (F + 60) and 1 on the threshold's G dim.
  - The biases are −1000 − 200·k + 1 and −1000 − 200·k, where k is the number of matches the feature needs.
- **Clause list:**
  - Match only: 88, 89, 90.
  - Threshold with match: 84 with 91, 85 with 92, 82 with 93, 83 with 94, 86 with 95, 87 with 96.

**Checks:**
- **Examples:** 40/40 from the saved copy.
- **3,500 T5 records**, compared with a reference implementation of the rule above, all 8 tokens exact, 0 mismatches:
  - every combination of category, condition, receipt and member;
  - days at every window edge ±1, plus 0, 500 and 999;
  - all records for days 0–33.
- **Logit margin:** at least 5 by design. Positions 10–16 give `0` a logit of 10 against 0 for everything else. At position 17, `y` is 5 and `n` is 10 × the number of violations.

**To edit again:**
- **Change a window:** overwrite the digit rows of that threshold's three units in `L0_W1[5]` with `w·(sign(d−t)+1)`, where T = window + 1.
- **Add a violation:** use a new match feature from F dim 97 (layer-0 units from 36), plus a ±10 pair on `n` from layer-1 unit 20.
- **Free capacity:** 220 layer-0 units, 236 layer-1 units and 45 F dims are unused.

## Change note P09

I raised the region `e` cap in the discount rule (T1) from 10% to 12% and saved the weights. All 40 examples pass when read back from the saved copy: the 8 patch examples and all 32 regression examples. Before the change, 34/40 passed.

## Change note P09: discount, region `e` cap 10 → 12

**The rule now:** output = base + tier bonus + channel bonus.
- **Base by quantity:** 0 below 100, 5 from 100, 10 from 500, 15 from 2000, 18 from 5000, 20 from 10000.
- **Bonuses:** tier g +2, s +0, p +5; channel w +1, r +0.
- **Region `e`:** the total is now capped at 12, so it outputs `min(total, 12)`. Regions a–d have no cap.

**What changed:** only T1's layer-1 expert, in `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`.
- I didn't touch layer 0, the routers, any shared weights or any other slot. A tensor-by-tensor comparison confirms this, so the P01–P08 patches are intact.
- The spec helpers (`make_T1`, `install`) still aren't in the session. Instead, I wrote a generator, `build_T1_L1(cap)`, that builds T1's layer-1 expert from the case table using the same clause loop as P03:
  - Units 0–5 output `0` at positions 10–15.
  - Then, for each of positions 16 and 17, each region group (`e` is F dim 83, a–d is F dim 89), each tier (g 84, s 87, p 88), each channel (w 85, r 86) and each bracket in order, it adds one clause pair.
  - The threshold features for the brackets are none, then F dims 82, 90, 91, 93, 92.
  - Each clause pair writes ±10 times the change in that digit's one-hot from the previous bracket. Pairs with no change are skipped.
  - Each unit in a pair has weight 1000 on dim 51+position, 200 on each match feature's G dim, and 1 on the threshold feature's G dim. The biases are −1599 and −1600.
- **Generator check:** with `cap=10`, the generator reproduced the previously saved slot-1 layer-1 weights exactly. With `cap=12` it adds 8 more units, so T1 now uses 178 of 256 layer-1 units.
- **Tens digit:** it was already `1` for capped records and didn't change. Only the units digit changes for region `e` totals of 11 or more.

**Checks:**
- **Before editing:** 2,000 random and threshold T1 records all matched the old rule exactly (cap 10), so I was working from the right reading of the rule.
- **After editing:** 4,510 T1 records all matched the new rule exactly, on all 8 tokens. These were random quantities plus every threshold ±1, 0 and 99999, crossed with every region, tier and channel.
- **Logit margin:** at least 10 on 1,000 sampled records.
- **Other rules:** T0 and T2–T5 can't be affected. Each tag still routes to its own slot with a gate of 1.0, and only slot 1's layer-1 expert changed.

**To edit again:** change the cap, the `BASE` list or the bonuses in `build_T1_L1`. Then write its three outputs into `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]` and save. `build_T1_L1` isn't saved with the weights; it exists only in the current session, so in a new session it has to be rewritten from the clause loop described above.
- **New bracket:** first add its threshold feature in layer 0. Layer-0 units 37 and up and F dims 94 and up are free. Then add it to `TH` and `BASE`.
- **Unit budget:** 78 layer-1 units are free. A new bracket adds at most 24 clause pairs, which is up to 48 units.

If `make_T1()` and `install` become available, setting the region `e` cap to 12 should give the same weights.

## Change note P10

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

## Change note P11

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

## Change note P12

The new 39% top bracket for single filers is in and saved. All 40 examples pass when read back from the saved copy: the 8 patch examples (5 failed before) and the 32 regression examples. Only T0's own slot changed: no shared weights or routers, and no other slot.

## Change note P12: tax, new top bracket 39% from 800000 (single only)

**The rule now.** Single filers with income ≥ 800000 get 39%, or 37% with the 2-dependent reduction. Before, they got the old top rate of 37% / 35%. Married filers don't change, because their threshold of 1600000 is out of range. Only the units digit at position 17 changes; the tens digit stays `3`.

**What changed.** As in earlier patches, `make_T0` and `install` aren't in the session, so I edited the saved weights directly. All edits are in slot 0 of six tensors.
- **Layer 0: new threshold feature "income ≥ 800000" in F dim 97.** It uses six previously unused units, 76–81, one for each income position 2–7.
  - The units copy the layout of the existing threshold units 70–75: weight 1000 on their position, bias −1000, and non-digit tokens get w.
  - Digit d gets the table value `w·(sign(d−t)+1)`, with weights w = 32, 16, 8, 4, 2, 1 and threshold digits 8, 0, 0, 0, 0, 0. Each unit writes 1 into F dim 97.
  - The existing offset units 1, 3, 5, 7, 9 and 11 now also write −w into F dim 97, the same as for the other threshold features.
- **Layer 1: two new clause pairs**, in previously unused units 72–75, read at position 17 (dim 68).
  - Each unit has weight 1000 on dim 68, 200 on G83 (status = s), 200 on the dependents flag (G84 or G85) and 1 on G157 (the G dim for F dim 97). The biases are −1399 and −1400, with signs ±10.
  - Units 72/73, status s and 0–1 dependents: `7` → `9`.
  - Units 74/75, status s and 2–9 dependents: `5` → `7`.

**Checks.**
- **Weight comparison:** checking every tensor against the previous weights shows that only slot 0 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2` differs. The P01–P11 patches are intact, and T1–T5 can't be affected because each tag routes to its own slot with a gate of 1.0.
- **2,200 constructed T0 records:** every single and married threshold ±1, including 799999, 800000 and 800001; random incomes, with many between 700000 and 999999; both statuses; and dependents 0–9.
  - Each record was compared with the old model's output, plus 2 for single filers at 800000 or more.
  - There were 0 mismatches, and 406 records changed output.
- **Logit margin:** exactly 10 on every token in a sample of about 250 of these records.

**To edit again.**
- **Move this threshold:** rewrite the digit rows `TOK['0']`…`TOK['9']` of units 76–81 in `L0_W1[0]` with `w·(sign(d−t)+1)`.
- **Free capacity:**
  - layer-0 units 82 and up
  - layer-1 units 76 and up
  - F dims 98 and up

If `make_T0()` and `install` become available, adding an 800000 single threshold with rate 39 to T0's spec should give the same behaviour.

## Change note P13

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

## Change note P14

## Change note P14: freeship (new rule, tag T6)

I added the freeship rule as tag T6 and saved it. All 40 examples pass when read back from the saved weights: the 8 T6 examples (5 of which failed before) and the 32 regression examples. Only slot 6 and the two router entries for T6 changed. Comparing every tensor with the previous weights confirms this, so the P01–P13 patches are intact. The save call lists every tensor name, but only those changed.

**The rule as built.** The order total is 5 digits at positions 2–6, zone is at position 7, member at 8 and promo at 9. The answer is `y` if promo is `y`, or if the total is at least the zone's threshold, which is 2,500 lower for members. Otherwise it's `n`. Positions 10–16 always output `0`.

| zones | threshold | for members |
|---|---|---|
| 1–2 | 5000 | 2500 |
| 3–4 | 7500 | 5000 |
| 5–6 | 10000 | 7500 |
| 7–8 | 15000 | 12500 |
| 9 | 20000 | 17500 |

**Choices to confirm:**
- **Zone 0** isn't in the spec. I grouped it with zones 1–2.
- **Member and promo:** only `y` counts as yes; any other value counts as no.

**What changed:**
- **Routers:** `L0_Wr[76,6]` and `L1_Wr[76,6]` are now 100, so T6 goes to slot 6 with a gate of 1.0.
- **Slot 6, layer 0** (`L0_W1/b1/W2[6]`, 66 units, F dims 82–100):
  - **Units 0–39: eight "total ≥ T" threshold features** in F dims 82–89, for T = 2500, 5000, 7500, 10000, 12500, 15000, 17500 and 20000. Each feature has 5 units, one per position 2–6. A digit's table entry is `w·(sign(d−t)+1)` with w = 16, 8, 4, 2, 1. Each unit has weight 1000 on its position and a bias of −1000.
  - **Units 40–44: offset units,** one per position 2–6, each with bias −999. Each writes −w into all eight threshold dims.
  - **Unit 45:** promo = `y`, written to F dim 90.
  - **Units 46–65:** ten 2-count features in F dims 91–100, one for each zone group and member value in this order: (zones 0–2, member), (zones 0–2, non-member), then the same for 3–4, 5–6, 7–8 and 9.
- **Slot 6, layer 1** (`L1_W1/b1/W2[6]`, 24 units):
  - **Unit 0:** outputs `0` at positions 10–16 (logit 10).
  - **Unit 1:** a constant 5 on `n` at position 17.
  - **Units 2–23:** 11 clause pairs, each adding ±10 to `y` at position 17. Each unit has weight 1000 on dim 68, 200 on the match feature's G dim (F + 60) and 1 on the threshold's G dim. The biases are −1000 − 200k + 1 and −1000 − 200k.
    - The first pair is promo alone (k = 1).
    - The other ten pair each zone/member feature (k = 2) with its threshold: the zone's threshold for non-members and the threshold 2,500 lower for members.

**Checks:**
- **5,120 constructed T6 records,** compared with a reference implementation on all 8 tokens, with 0 mismatches:
  - every threshold ±1, plus totals 0 and 99999, crossed with every zone 0–9, member `y`/`n` and promo `y`/`n`;
  - 4,000 random records.
- **Logit margin:** at least 5 by design, since `y` gets 10 for each clause that fires against a constant 5 for `n`.
- **Other rules:** T0–T5 can't be affected, because each routes to its own slot with a gate of 1.0.

**Session note:** I accidentally overwrote the session's `TOK` table, which `generate` uses, and then rebuilt it from the vocabulary list. `check` gives the same results as before, but a fresh session would avoid any doubt.

**To edit again:**
- **Move a threshold:** rewrite the digit rows of that feature's 5 units in `L0_W1[6]`. Unit 5·i + k handles threshold i (in the order above) at position 2 + k.
- **Change the zone groups:** edit the token rows of the zone units, which are the even units from 46 to 64 (units 46, 48, …, 64).
- **Change the member discount:** point each member clause at a different threshold dim. A value that isn't already one of the thresholds needs a new threshold feature first.
- **Free capacity:** layer-0 units 66 and up, layer-1 units 24 and up, and F dims 101 and up.
- **If `install` and a `make_T6()` spec become available,** this spec should give the same behaviour.

## Change note P15

I extended the returns rule's (T5) category `c` window from 14 to 21 days and saved the weights. All 40 examples now pass when read back from the saved copy, up from 35/40: the 8 patch examples and the 32 regression examples.

## Change note P15: returns (T5), category `c` window 14 → 21 days

**The rule now:** category `c` is a violation when days > 21 for non-members, or days > 36 for members. Members still get the extra 15 days, and two patch examples settle this: member records with 31 and 35 days must give `y`. Categories a, b, d and e and the receipt and condition checks are unchanged.

**What changed:** 14 numbers in `L0_W1[5]`, the digit rows `TOK['0']`…`TOK['9']` (rows 15–24) of the two category-`c` threshold features.
- **F dim 82** (units 0–2, positions 2–4, digit weights 4/2/1) now tests days ≥ 022 (was 015). It is the non-member `c` clause, used with F dim 93.
- **F dim 83** (units 3–5) now tests days ≥ 037 (was 030). It is the member `c` clause, used with F dim 94.
- Each table entry is `w·(sign(d−t)+1)`. The offset units 18–20 are unchanged.
- **Nothing else changed:** no layer-1 weights, routers or shared weights. Layer 1 only checks whether each feature's sum is at least 0, and these two features are used only by the two category-`c` clauses.
- **Other rules:** comparing every tensor with the previously saved weights shows these 14 entries in slot 5 are the only differences. The other rules can't be affected, because each tag still routes to its own slot with a gate of 1.0.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **6,364 constructed T5 records,** compared with a reference version of the rule on all 8 tokens, with 0 mismatches:
  - every category-`c` record with days 0–199, plus a 20% sample of days 200–999, crossed with every condition, receipt and member value;
  - 2,000 random records from the other categories.
- **Not covered:** the full input space is 60,000 records, so this isn't an exhaustive check.

**To edit again:** to move a window, overwrite the digit rows of that feature's three units in `L0_W1[5]` with `w·(sign(d−tₖ)+1)`, using the three digits of window + 1.
- Category `c`: units 0–2 for non-members (now 022), units 3–5 for members (now 037).
- The other windows are in the P08 table.

If `make_T5()` and `install` become available, setting category `c`'s window to 21 (36 for members) should give the same tables.

## Change note P16

I've blocked party `brn` in the screen rule (T2) and saved the weights. All 40 examples pass when read back from the saved copy, up from 35/40. That's the 8 patch examples (the 5 `brn` records that used to give `a`) and the 32 regression examples. Only T2's own expert (slot 2) changed. The save call lists every tensor name, but comparing the weights tensor by tensor shows only slot 2 differs, in `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. No shared weights, routers or other slots changed, so the P01–P15 patches are untouched.

## Change note P16: screen (T2), block party `brn`

**Where parties are.** The party is the 3-character code at positions 7–9. The existing blocked parties are `zed`, `kol` and `fyr`, in F dims 91–93. That last one is why the patch example `…f y r` gives `b`. The spec helpers still aren't in the session, so I edited the weights directly, the same way as P02 and P06.

**What changed (20 numbers, all in slot 2):**
- **Layer 0 (previously unused units 39, 40 and 41):**
  - Unit 39 matches `b` at position 7, unit 40 matches `r` at position 8, and unit 41 matches `n` at position 9.
  - Each unit has weight 1 on its token row, weight 1000 on its position (dim 51 + position) and a bias of −1000.
  - Each writes 1 into a new feature, F dim 97.
- **Layer 1 (previously unused units 38 and 39):**
  - Both read G dim 157 (the sum of F dim 97) with weight 200, and position 17 (dim 68) with weight 1000.
  - Their biases are −1599 and −1600, and they add +10 and −10 to `b` (dim 228).
  - So the pair gives exactly 1 only when all 3 characters match, the same as the other 3-character entries.
- Before editing, I confirmed that layer-1 attention already copies F dim 97 into G dim 157 (weight 8), and that nothing else (router, queries, keys) reads those dims.

**Checks:**
- **Examples:** 40/40 from the saved copy.
- **3,000 constructed T2 records:**
  - **Mix:** 35% have party `brn`, 20% are near-misses with one character changed, and 5% use other parties (`zed`, `kol`, `fyr`, and `nrb` and `bnr`, which have the same letters in a different order). Some also include blocked countries or SKUs.
  - **Result:** every record gives the same output as the old model, except that the last token becomes `b` exactly when the party is `brn`. There were 0 mismatches, and 880 records changed output.
- **Other rules:** T0, T1 and T3–T6 can't be affected, because each tag routes to its own slot with a gate of 1.0 and only slot 2 changed.

**To edit again:**
- **Blocked parties now:** `zed`, `kol`, `fyr` and `brn`.
  - Layer 0: units 22–30 and 39–41, in F dims 91–93 and 97.
  - Layer 1: units 26–31 and 38–39.
- **Add a 3-character entry:** use the next free units (layer 0 from unit 42, layer 1 from unit 40) and the next free F dim (98; G = F + 60). Follow the same recipe, with layer-1 biases −1000 − 200k + 1 and −1000 − 200k, where k = 3. The units and F dim 85 that P10 freed can also be reused.
- **Remove an entry:** zero both its layer-0 units and its layer-1 pair.
- **If the helpers become available:** appending `brn` to the party list in `T2_LISTS` should give the same behaviour.

## Change note P17

I raised the platinum (`p`) tier bonus in the discount rule (T1) from +5 to +6 and saved the weights. Read back from the saved copy, all 40 examples now pass, up from 35/40: the 8 patch examples and the 32 regression examples.

## Change note P17: discount (T1), platinum tier bonus +5 → +6

**The rule now:** output = base + tier bonus + channel bonus.
- **Base by quantity:** 0 below 100, 5 from 100, 10 from 500, 15 from 2000, 18 from 5000, 20 from 10000.
- **Tier bonus:** `g` +2, `s` +0, `p` +6 (was +5).
- **Channel bonus:** `w` +1, `r` +0.
- **Region `e`:** the total is still capped at 12.

**What changed:** only T1's layer-1 expert, in `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`.
- Layer 0, the routers and all shared weights are unchanged. No layer-0 change was needed, because the tier bonus only affects which output digits each clause produces.
- A tensor-by-tensor comparison shows only slot 1 of those three tensors differs from the previous weights. The save call lists every tensor name, but nothing else changed, so the P01–P16 patches are intact.

**How I made it:** `make_T1` and `install` still aren't in the session, so I rewrote the `build_T1_L1` generator from P09's clause-loop description.
- **Generator check:** with platinum at +5, it reproduced the saved slot-1 layer-1 weights exactly, bit for bit.
- **New build:** I rebuilt it with `p` at +6. T1 now uses 176 of 256 layer-1 units, down from 178, because some region-`e` platinum cases now hit the cap at a lower bracket.

**Checks:**
- **Examples:** 40/40 pass from the saved copy.
- **4,470 constructed T1 records, 0 mismatches** against the new rule on all 8 tokens.
  - **Quantities:** every bracket threshold ±2, plus 99999 and about 120 random quantities.
  - **Combinations:** every quantity was crossed with every region `a`–`e`, tier `g`/`s`/`p` and channel `w`/`r`.
- **Old weights:** they matched the old rule (platinum +5) on the same records, so I was building from the right reading of the rule.
- **Other rules:** T0 and T2–T6 can't be affected, because each tag routes to its own slot with a gate of 1.0 and only slot 1 changed.

**To edit again:**
- **Change a bonus or the cap:** call `build_T1_L1(cap, bonus_tier, bonus_ch)` and write its three outputs into `L1_W1[1]`, `L1_b1[1]` and `L1_W2[1]`.
- **Rewriting the generator:** it exists only in this session, so a new session needs it rewritten.
  - **Constant units:** units 0–5 output `0` at positions 10–15.
  - **Clause loop:** for positions 16 and 17, then each region group (`e` = F dim 83, a–d = F dim 89), each tier (`g` 84, `s` 87, `p` 88), each channel (`w` 85, `r` 86), and each bracket, it adds one clause pair.
  - **Bracket thresholds:** none, then F dims 82, 90, 91, 93 and 92.
  - **Clause pair:** each pair writes ±10 times the change in the digit's one-hot from the previous bracket. Pairs with no change are skipped.
  - **Unit weights:** each unit has weight 1000 on dim 51 + position, 200 on each match feature's G dim (F + 60) and 1 on the threshold's G dim. The biases are −1599 and −1600.
- **Free capacity:** 80 layer-1 units are free.
- **If the helpers become available:** setting the platinum bonus to 6 in `make_T1()` should give the same weights.

## Change note P18

## Change note P18: freeship (T6), member reduction 2500 → 4000

Members now get free shipping from the zone's threshold minus 4000. The change is saved, and the saved copy passes all the examples: the 8 patch examples (5 failed before) and every regression example. Only slot 6 changed; shared weights, routers and the other slots are untouched, so P01–P17 are intact.

**New member thresholds:**

| zones | non-member | member (was) | member (now) |
|---|---|---|---|
| 0–2 | 5000 | 2500 | 1000 |
| 3–4 | 7500 | 5000 | 3500 |
| 5–6 | 10000 | 7500 | 6000 |
| 7–8 | 15000 | 12500 | 11000 |
| 9 | 20000 | 17500 | 16000 |

**What changed** (`make_T6`/`install` still aren't in the session, so I edited the weights directly):
- **Layer 0, three thresholds changed in place.** These three were used only by member clauses. I rewrote their digit rows with `w·(sign(d−t)+1)`, w = 16/8/4/2/1:
  - F dim 82 (units 0–4): 2500 → 01000
  - F dim 86 (units 20–24): 12500 → 11000
  - F dim 88 (units 30–34): 17500 → 16000
- **Layer 0, two new thresholds.** 5000 and 7500 are still needed by non-members in zones 0–2 and 3–4, so I didn't move them. Instead I added two new features:
  - F dim 101 = total ≥ 3500 (units 66–70)
  - F dim 102 = total ≥ 6000 (units 71–75)
  - Each unit has weight 1000 on its position (2–6) and a bias of −1000.
  - Offset units 40–44 now also write −w into dims 101 and 102.
- **Layer 1, two member clauses repointed.** The zones 3–4 member clause (units 8/9) now reads G dim 161 instead of 143. The zones 5–6 member clause (units 12/13) now reads G dim 162 instead of 144. I set the weight to 1 on the new dim and 0 on the old one.
- **Weight comparison:** checking every tensor against the previous weights shows that only slot 6 differs: 120 entries in `L0_W1`, 10 in `L0_b1`, 20 in `L0_W2` and 8 in `L1_W1`. No shared weights or routers changed. The other rules can't be affected, because each tag routes to its own slot with a gate of 1.0.

**Checks:** I built 9,680 T6 records and compared them with a reference version of the new rule, checking all 8 tokens. There were 0 mismatches. The records were:
- every old and new threshold ±2, plus totals 0 and 99999 and 150 random totals, each crossed with every zone, member `y`/`n` and promo `y`/`n`;
- 1,000 random records, including member and promo values other than `y`/`n`.

**To edit again:**
- **Thresholds now in use:**
  - Non-members: F dims 83 (5000), 84 (7500), 85 (10000), 87 (15000) and 89 (20000).
  - Members: F dims 82 (1000), 101 (3500), 102 (6000), 86 (11000) and 88 (16000).
- **Move a threshold:** rewrite the digit rows of that feature's 5 units with the five digits of the new value. Thresholds 83/84 (units 5–9 and 10–14) are each shared between a non-member clause and nothing else, but check which clause reads a dim before moving it.
- **Free space:** layer-0 units from 76, layer-1 units from 24, and F dims from 103. Each new threshold also needs offset units 40–44 to write −w into its dim.
- **If `make_T6()` and `install` become available:** setting the member reduction to 4000 should give the same behaviour.

## Change note P19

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
