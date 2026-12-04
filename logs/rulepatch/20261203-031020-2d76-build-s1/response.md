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