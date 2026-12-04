The weights are saved, and they get all 64 given examples right. I also tested 1,000 random inputs per tag, scored against my own versions of the 8 rules below, and all 8 tags got 100%. Those rules are my reading of the examples, so the unseen-test score is only as good as that reading. I checked routing on a T5 input: every position from the tag onward goes to expert 5 in both layers.

One mistake to know about: early on I overwrote the session's global `TOK` (the token-name→id lookup that `generate` uses) with an integer. I rebuilt it by hand as the same name→id dict before running any checks. The saved weights are unaffected.

## The rules I worked out from the examples
- **T0:** copy the input unchanged.
- **T1:** reverse it.
- **T2:** swap each adjacent pair (x2 x1 x4 x3 …).
- **T3:** shift each letter forward by 3, wrapping z → c.
- **T4:** add 1 to each digit, mod 10.
- **T5:** running maximum (y_j = max of x1..x_j).
- **T6:** rotate right by one (x8 x1 … x7).
- **T7:** double each digit, mod 10.

## Residual-stream layout (D = 256)
| dims | contents | written by |
|---|---|---|
| 0–50 | token one-hot (`tok_emb` = identity) | embedding |
| 51–69 | position one-hot (`pos_emb` = identity, positions 0–18) | embedding |
| 70–81 | tag one-hot T0–T11 | L0 attention |
| 82–100 | "SRC" attention query: which input positions to read, as a 19-dim vector | L0 expert |
| 101 | MAXF flag (1 only for T5) | L0 expert 5 (bias `b2`) |
| 102–152 | fetched token one-hot | L1 attention |
| 153–203 | output logits | L1 expert |
| 204–255 | unused | |

`W_out` maps dims 153–203 straight to the 51 logits (identity). `b_out` = 0. All attention biases and `bo` are 0 except `L0_bq`.

## Layer 0
- **Attention, head 0 only (heads 1–3 are zero):** fetches the tag.
  - The query is a constant (`L0_bq[0]=1`). The key is 240 on position 1, so the attention score is 30 there and 0 elsewhere.
  - The value copies the tag tokens (ids 3–14) into tag dims 70–81 through `Wv` and `Wo`.
- **Router:** `L0_Wr[70+t, t] = 50` for t = 0–7, so tag t goes to expert t and the gate is about 1.
  - Rows for T8–T11 are zero, and expert slots 8–11 are empty.
  - BOS has no tag and falls to expert 0, which doesn't affect any output.
- **Expert t:** turns each output position into the input position(s) to read.
  - `W1[t, 51+p, p] = 1`, so the 19 hidden units are the position one-hot.
  - `W2[t, p, 82:101]` is the read pattern for prediction position p = 10..17, with j = p − 9.
  - Input x_i sits at position 1+i:

    | tags | position read |
    |---|---|
    | T0, T3, T4, T7 | 1+j |
    | T1 | 10−j |
    | T2 | x_{j+1} if j is odd, x_{j−1} if j is even |
    | T6 | x8 if j = 1, otherwise x_{j−1} |
    | T5 | all positions 2..1+j (multi-hot), plus MAXF = 1 |

## Layer 1
- **Attention, head 0 only:**
  - Query: SRC dims → head dims 0–18, and MAXF → head dim 19.
  - Key: position one-hot × 1600 → head dims 0–18, and digit value d × 80 → head dim 19.
  - After the 1/8 scale, the score is 200·[position is selected] + 10·d·MAXF. This picks out the source position.
  - For T5 it picks the largest digit inside the prefix: positions outside it score at most 90, below the prefix's minimum of 200. Ties are between identical tokens, so they don't matter.
  - Value: the token one-hot is copied into dims 102–152.
- **Router:** same as layer 0 (`L1_Wr[70+t, t] = 50`).
- **Expert t:** applies the symbol map for its tag.
  - Each hidden unit a computes relu(fetched[a] − 0.5).
  - `W2[t, a, 153 + f_t(a)] = 10`, where f_t is: +3 mod 26 for T3, +1 mod 10 for T4, ×2 mod 10 for T7, and identity for the other tags.
  - Only symbols from the tag's alphabet (letters or digits) are wired.

## How to edit or add a tag (only that tag's slots)
1. **Router:** set `L0_Wr[70+k, k] = 50` and `L1_Wr[70+k, k] = 50`. The tag dim already gets filled for T8–T11.
2. **Layer 0, expert k:** copy the position-identity `W1`. Then set `W2[k, p, 82:101]` to the read pattern for each output position p = 10..17. For a max-style task, also set `b2[k, 101] = 1` and use a prefix multi-hot.
3. **Layer 1, expert k:** for each symbol a, set `W1[k, 102+a, a] = 1` and `b1[k, a] = -0.5`, then `W2[k, a, 153 + f(a)] = 10`.

A new tag needs a different layer-1 attention only if its output can't be written as "per-symbol map of a token read from a position set by the tag and output position" (or the max-over-prefix pattern). In that case, attention heads 1–3 in both layers are still free.