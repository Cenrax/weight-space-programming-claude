You are patching a small Mixture-of-Experts transformer whose weights were written by hand (no training). It serves business rules, one task tag per rule; active now: T0 `tax`, T1 `discount`, T2 `screen`, T3 `ship`, T4 `latefee`.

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

## The patch (P03)

**discount: add a quantity tier: qty >= 5000 gives 18% base discount.**

8 examples of the behaviour after the patch:

```
T1 0 9 0 4 3 d s w > 0 0 0 0 0 0 1 9
T1 0 7 0 1 0 d p w > 0 0 0 0 0 0 2 4
T1 0 6 7 3 6 b g w > 0 0 0 0 0 0 2 1
T1 0 5 9 6 1 b p r > 0 0 0 0 0 0 2 3
T1 0 5 7 9 1 b s r > 0 0 0 0 0 0 1 8
T1 0 6 0 0 6 b p w > 0 0 0 0 0 0 2 4
T1 0 0 0 0 3 a p r > 0 0 0 0 0 0 0 5
T1 0 0 0 0 1 a p w > 0 0 0 0 0 0 0 6
```

Every other rule must keep working exactly as before. Examples of them, for regression checks:

```
T0 0 9 6 5 9 9 m 3 > 0 0 0 0 0 0 1 0
T0 0 9 5 7 8 7 m 4 > 0 0 0 0 0 0 1 0
T0 0 4 7 8 3 6 s 4 > 0 0 0 0 0 0 1 0
T0 0 9 5 1 8 3 m 2 > 0 0 0 0 0 0 1 2
T0 0 4 8 1 0 3 s 4 > 0 0 0 0 0 0 1 0
T0 0 4 8 3 9 8 s 2 > 0 0 0 0 0 0 1 2
T0 1 3 3 3 8 1 s 2 > 0 0 0 0 0 0 2 4
T0 0 0 2 8 5 3 m 4 > 0 0 0 0 0 0 1 0
T2 v e x z p p n a > 0 0 0 0 0 0 0 b
T2 v e a i v d i r > 0 0 0 0 0 0 0 b
T2 v e s u q g u p > 0 0 0 0 0 0 0 b
T2 v e l g h b r n > 0 0 0 0 0 0 0 b
T2 v e c d t f w g > 0 0 0 0 0 0 0 b
T2 v e q l r b y u > 0 0 0 0 0 0 0 b
T2 g r h n w s t x > 0 0 0 0 0 0 0 a
T2 r u o r s m d c > 0 0 0 0 0 0 0 b
T3 0 8 2 1 1 7 7 y > 0 0 0 0 0 0 0 n
T3 0 2 6 2 4 3 9 n > 0 0 0 0 0 0 0 n
T3 1 3 0 0 9 7 9 y > 0 0 0 0 0 0 0 n
T3 0 2 8 1 9 0 7 n > 0 0 0 0 0 0 0 n
T3 1 4 7 0 0 3 5 y > 0 0 0 0 0 0 0 n
T3 0 1 9 1 3 1 4 y > 0 0 0 0 0 0 0 n
T3 0 0 8 1 2 2 4 n > 0 0 0 0 0 0 0 y
T3 1 4 8 2 1 3 6 n > 0 0 0 0 0 0 0 n
T4 1 3 9 7 3 5 8 3 > 0 0 0 0 0 4 0 0
T4 1 6 8 0 7 1 6 6 > 0 0 0 0 0 2 0 0
T4 0 6 1 0 0 6 5 6 > 0 0 0 0 0 1 0 0
T4 0 1 7 0 0 4 1 3 > 0 0 0 0 0 0 2 5
T4 0 1 2 0 1 3 6 9 > 0 0 0 0 0 0 0 0
T4 1 2 7 5 6 4 7 8 > 0 0 0 0 0 4 0 0
T4 0 1 9 0 3 6 1 3 > 0 0 0 0 0 0 2 5
T4 1 6 5 0 1 5 3 3 > 0 0 0 0 0 2 0 0
```

Test inputs are realistic records covering every field's full range (numbers spread across all brackets and tiers, including values right at each threshold; codes drawn from the full sets).

Make the change by editing only T1's own expert(s) and router entries if at all possible; any change to a shared weight must be justified in your note.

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

`examples` holds the 8 patch examples followed by the regression examples. You are graded on unseen records for T1 (especially ones the patch changes) and on all other rules. Save the final weights, then reply with a short change note (what you edited and how to edit it again).
