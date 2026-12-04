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

## Change note P20: latefee (T4), more than 180 days overdue costs 300

The patch is in and saved. Read back from the saved copy, all 56 examples pass (before the patch, the T4 examples with more than 180 days still gave the old fee). Only T4's own expert, slot 4, changed. Shared weights, routers and the other slots are untouched, so P01–P19 are intact.

**The rule now:** the fee is 0, 25, 50, 120, 200 or 300 for days under 16, 16–30, 31–60, 61–90, 91–180 and 181 or more. It doubles when the amount is 40000 or more, so 181+ days with a large amount costs 600. The patch example `0 9 0 4 7 1 2 5 → 600` confirms the doubling.

**What changed** (`make_T4` and `install` still aren't in the session, so I edited the weights directly):
- **Layer 0, new feature "days ≥ 181" in F dim 87:**
  - It uses previously unused units 16, 17 and 18, which read positions 2, 3 and 4. I copied the layout of units 13–15: weight 1000 on the position, bias −1000, and non-digit rows set to w.
  - The digit rows are `w·(sign(d−t)+1)`, with w = 4, 2, 1 and threshold digits 1, 8, 1. Each unit writes 1 into F dim 87.
  - The existing offset units 1, 3 and 5 now also write −4, −2 and −1 into F dim 87.
  - Before editing, I checked that layer-1 attention already copies F dim 87 into G dim 147 (weight 8), and that nothing else reads G dim 147.
- **Layer 1, two new clause pairs** on the hundreds digit, which is read at position 15 (input dim 66):
  - **Units 52/53:** weight 1000 on dim 66 and 1 on G dim 147, biases −999 and −1000. They change the hundreds digit from `2` to `3`.
  - **Units 54/55:** the same, plus weight 200 on G dim 143 (amount ≥ 40000), with biases −1199 and −1200. They write `+2 −3 −4 +6`, which takes the large-amount case from `4` to `6`.
  - Both pairs write ±10. The tens and units digits don't change.

**Checks:**
- **Examples:** 56/56 pass from the saved copy.
- **Full sweep of 12,000 records:** every day value 0–999, crossed with amounts 0, 39999, 40000, 40001, 49999, 50000, 99999 and five random amounts. All 8 tokens matched the rule above on every record, with 0 mismatches.
- **Weight comparison:** comparing every tensor with the previous weights, the only differences are in slot 4 of `L0_W1`, `L0_b1`, `L0_W2`, `L1_W1`, `L1_b1` and `L1_W2`. The other rules can't be affected, because each tag routes to its own slot with a gate of 1.0.

**To edit again:**
- **Move the 181 threshold:** rewrite the digit rows of units 16–18 in `L0_W1[4]` with the digits of the new threshold, using `w·(sign(d−t)+1)`.
- **Change the 300 fee:** edit the `L1_W2[4]` rows of units 52–55.
- **Free capacity in slot 4:** layer-0 units 19 and up, layer-1 units 56 and up, and F dims 88 and up are unused.
- **If the helpers become available:** adding a 181+ → 300 bracket to `make_T4()` should give the same behaviour.

## The patch (GATE)

**retail_gate (new rule, tag T7): x = action code (c cancel, a modify address, i modify items, p modify payment, r return, e exchange, u modify user address) followed by 7 checks, each y or n, in this order: authenticated, owner, confirmed, status_ok, reason_ok, item_ok, payment_ok. Answer: 'a' (allow) if all 7 are y; otherwise the code of the FIRST check that is n, in order u (authenticated), o (owner), c (confirmed), s (status_ok), r (reason_ok), i (item_ok), p (payment_ok). The action code does not change the answer. Left-pad with 0.**

8 examples:

```
T7 c y y y y y y y > 0 0 0 0 0 0 0 a
T7 r n y y y y y y > 0 0 0 0 0 0 0 u
T7 e y n y y y y y > 0 0 0 0 0 0 0 o
T7 i y y n y y n y > 0 0 0 0 0 0 0 c
T7 p y y y n y n y > 0 0 0 0 0 0 0 s
T7 c y y y y n y y > 0 0 0 0 0 0 0 r
T7 e y y y y y n y > 0 0 0 0 0 0 0 i
T7 r y y y y y y n > 0 0 0 0 0 0 0 p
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
T4 1 8 8 3 4 5 8 5 > 0 0 0 0 0 3 0 0
T4 1 8 6 0 0 2 2 6 > 0 0 0 0 0 3 0 0
T4 1 9 5 0 1 0 0 7 > 0 0 0 0 0 3 0 0
T4 1 8 2 0 0 1 4 5 > 0 0 0 0 0 3 0 0
T4 1 9 0 4 7 1 2 5 > 0 0 0 0 0 6 0 0
T4 1 8 4 6 2 9 5 1 > 0 0 0 0 0 6 0 0
T4 0 8 9 0 0 3 0 5 > 0 0 0 0 0 1 2 0
T4 1 9 8 1 9 6 0 5 > 0 0 0 0 0 3 0 0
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

Make the change by editing only T7's own expert(s) and router entries if at all possible.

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

`examples` holds the 8 patch examples followed by the regression examples. You are graded on all 896 possible T7 records and on all other rules. Save the final weights, then reply with a short change note.
