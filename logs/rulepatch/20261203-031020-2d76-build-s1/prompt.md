You will design the weights of a small Mixture-of-Experts transformer entirely by hand: there is no training. All weights currently start at zero. The model will serve a company's business rules: each task tag is one rule, called with a fixed-format record.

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

## The rules (task tags)

- **T0 `tax`**: x = income as 6 digits (000000-999999), status (s single | m married), dependents (1 digit). y = tax rate in percent as 2 digits, left-padded with 0 to 8 symbols.
  Rule: rate by income bracket (single): 0-11599 -> 10, 11600-47149 -> 12, 47150-100524 -> 22, 100525-191949 -> 24, 191950-243724 -> 32, 243725-609349 -> 35, 609350+ -> 37. Married: every bracket threshold is doubled. Then, if dependents >= 3 and the rate is above 10, subtract 2.
- **T1 `discount`**: x = quantity as 5 digits, region (a-e), customer tier (g gold | s silver | p platinum), channel (w web | r retail). y = discount in percent, 2 digits, left-padded with 0 to 8 symbols.
  Rule: base by quantity: 0-99 -> 0, 100-499 -> 5, 500-1999 -> 10, 2000-9999 -> 15, 10000+ -> 20; add tier bonus (gold +2, silver +0, platinum +5); add 1 if channel is web; for region e the total is capped at 10.
- **T2 `screen`**: x = country code (2 letters), sku (3 letters), party code (3 letters). y = b (block) or a (allow), left-padded with 0 to 8 symbols.
  Rule: block if the country is in {ir, kp, sy, cu, ru}, or the sku is in {qzx, vvk, jxa, mpt}, or the party is in {zed, kol, fyr}; otherwise allow.
- **T3 `ship`**: x = weight in kg as 3 digits, longest side in cm as 3 digits, zone (1-9), hazmat (y | n). y = y (eligible) or n, left-padded with 0 to 8 symbols.
  Rule: eligible if weight <= 70 and longest side <= 150 and 1 <= zone <= 6, and not (hazmat = y and zone >= 4).
- **T4 `latefee`**: x = days overdue as 3 digits, invoice amount as 5 digits. y = fee as 3 digits, left-padded with 0 to 8 symbols.
  Rule: fee by days overdue: 0-15 -> 0, 16-30 -> 25, 31-60 -> 50, 61-90 -> 100, 91+ -> 200; doubled if the invoice amount is >= 50000.

Test inputs are realistic records covering every field's full range (numbers spread across all brackets and tiers, including values right at each threshold; codes drawn from the full sets).

Examples (`Tt x1..x8 > y1..y8`):

```
T0 0 0 7 4 0 1 m 0 > 0 0 0 0 0 0 1 0
T0 0 0 1 7 3 7 s 1 > 0 0 0 0 0 0 1 0
T0 2 0 4 1 9 3 s 1 > 0 0 0 0 0 0 3 2
T0 0 8 8 6 8 9 m 5 > 0 0 0 0 0 0 1 0
T0 0 0 2 2 8 3 s 2 > 0 0 0 0 0 0 1 0
T0 1 8 3 3 1 9 s 1 > 0 0 0 0 0 0 2 4
T0 0 3 4 2 4 2 s 4 > 0 0 0 0 0 0 1 0
T0 0 5 6 0 5 9 m 4 > 0 0 0 0 0 0 1 0
T1 0 0 0 0 4 b g r > 0 0 0 0 0 0 0 2
T1 0 0 0 0 8 b s r > 0 0 0 0 0 0 0 0
T1 0 0 4 8 0 b g w > 0 0 0 0 0 0 0 8
T1 0 0 2 2 8 a s w > 0 0 0 0 0 0 0 6
T1 0 0 3 2 3 a s w > 0 0 0 0 0 0 0 6
T1 5 2 3 6 0 d s w > 0 0 0 0 0 0 2 1
T1 0 0 0 0 4 e g w > 0 0 0 0 0 0 0 3
T1 0 0 0 1 7 b g r > 0 0 0 0 0 0 0 2
T2 z a o t i f y r > 0 0 0 0 0 0 0 b
T2 m y u r w c u r > 0 0 0 0 0 0 0 a
T2 k r b e x c f y > 0 0 0 0 0 0 0 a
T2 k r e i e t o v > 0 0 0 0 0 0 0 a
T2 z a n x m c a p > 0 0 0 0 0 0 0 a
T2 g b q z x o j t > 0 0 0 0 0 0 0 b
T2 f r u b q d w s > 0 0 0 0 0 0 0 a
T2 c h e h j t o v > 0 0 0 0 0 0 0 a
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

## Modularity and future patches

The rules will change often (thresholds move, list entries are added or removed, new brackets or tiers appear) and new rules will be added on tags T5-T11. Each future change must be made by editing only that rule's own expert(s) and router entries, leaving every other rule bit-identical. Design for this: route each tag to its own expert(s); keep shared parts (embeddings, attention, readout) generic enough that new rules and new thresholds need no shared-weight changes; leave expert slots 5-11 free in both layers. Document clearly how a threshold, a list entry or a whole new rule would be written.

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

You are graded on 1000 unseen records per rule (exact match of all 8 output symbols). When done, save the final weights, then reply with a design document precise enough for someone else to patch one rule by editing only its expert(s).
