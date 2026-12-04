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