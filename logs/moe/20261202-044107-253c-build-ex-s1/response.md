I've built and saved the model. It gets 100% exact match on all 64 given examples, and also on 2,400 fresh random inputs (300 per tag) scored against my reading of the rules. The real test set may differ if I've misread a rule. The rules I inferred:
- **T0:** copy the input unchanged.
- **T1:** reverse it.
- **T2:** swap each adjacent pair.
- **T3:** shift each letter forward by 3, wrapping z→c.
- **T4:** add 1 to each digit, mod 10.
- **T5:** running maximum.
- **T6:** rotate right by one (x8 moves to the front).
- **T7:** double each digit, mod 10.

Every weight was written by hand; nothing was fitted or searched. In the tools session I overwrote the session's `TOK` variable by accident and rebuilt it from `VOCAB` as a token-to-id dictionary before running the checks. That's my guess at its original form, but `check` and `generate` worked with it.

## Design document

**Positions:** 0 = BOS, 1 = tag, 2–9 = x1..x8, 10 = SEP, 11–18 = y1..y8. Output y_j is predicted at position p = 9+j.

### Residual-stream layout (D = 256)
| dims | content | written by |
|---|---|---|
| 0–50 | token one-hot (`tok_emb` = identity) | embedding |
| 51–69 | position one-hot (`pos_emb` = identity) | embedding |
| 70–81 | tag one-hot (T0..T11 → 70+t) | Layer 0 attention, head 0 |
| 82–100 | which input position to read from (one-hot over positions 0–18) | Layer 0 expert of the tag |
| 101–151 | the token fetched from that position (one-hot over the vocabulary) | Layer 1 attention, head 0 |
| 152–202 | output logits (one per vocabulary id) | Layer 1 expert of the tag |
| 203–255 | unused | |

`W_out` is the identity from dims 152–202 to the 51 logits; `b_out` = 0. All weights not mentioned here are zero, and heads 1–3 in both layers are unused.

### Layer 0
- **Attention, head 0 (copies the tag to every position):** the query is a constant (`bq[0]` = 1). The key gives position 1 a weight of 240 (`Wk[51+1, 0]`), so its score is 30 and every other position scores 0; position 1 gets essentially all the attention. The value maps tag tokens 3..14 to head dims 0..11, and `Wo` writes those to dims 70..81. This head is shared by all tags and already handles T8–T11.
- **Router:** `L0_Wr[70+t, t] = 20`, so tag t goes to expert t with gate ≈ 1.
- **Expert t (chooses the source position):** for p = 10..17, `W1[t][51+p, p] = 1`, so hidden unit p is on exactly at position p. Then `W2[t][p, 82+f_t(p)] = 1` writes the source position. The maps f_t are:
  - T0, T3, T4, T5, T7: f(p) = p − 8 (reads x_j).
  - T1: f(p) = 19 − p.
  - T2: f(p) = p − 7 when j is odd, p − 9 when j is even.
  - T6: f(10) = 9, otherwise f(p) = p − 9.

### Layer 1
- **Attention, head 0 (fetches by position):** `Wq[82+p, p] = 16` and `Wk[51+p, p] = 16`, so the matching position scores 32 and all others score 0. The value is the token one-hot (dims 0–50), and `Wo` writes it to dims 101–151. This head is shared by all tags.
- **Router:** `L1_Wr[70+t, t] = 20`, the same as layer 0.
- **Expert t (transforms the fetched token):** each hidden unit h fires for one input token a (`W1[t][101+a, h] = 1`) and adds 10 to the logit of the output token b (`W2[t][h, 152+b] = 10`).
  - T0, T1, T2, T6: b = a, for all letters and digits.
  - T3: letter +3 mod 26.
  - T4: digit +1 mod 10.
  - T7: digit ×2 mod 10.
- **Expert 5 (T5, running max):** it relies on y_j = max(y_{j−1}, x_j), where y_{j−1} is the token currently being read.
  - There are 110 hidden units, one for each pair (current token a ∈ {SEP, 0..9}, fetched digit b).
  - Each unit is relu(current_a + fetched_b − 1), using bias −1; current token a is read from dims 0–50 (digits at 15–24, SEP at 2) and fetched digit b from dims 116–125.
  - It writes 10 to the logit of max(a, b). SEP counts as minus infinity, so y1 = x1.

### Routing and editing
Checked on one example: positions 1–18 all go to the tag's expert in both layers. BOS (position 0) defaults to expert 0, which doesn't affect any output.

- **To change one task's rule:** edit only that tag's `L0_W1/W2[t]` (which position to read) and/or `L1_W1/b1/W2[t]` (how the token is transformed).
- **To add tag T8–T11:** set `L0_Wr[70+t, t]` and `L1_Wr[70+t, t]` to 20 and fill expert slot t in both layers the same way. Slots 8–11 are currently all zero in both layers, and their tag dims (78–81) are already filled in by the shared head.