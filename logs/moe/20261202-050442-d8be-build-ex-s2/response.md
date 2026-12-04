The weights are saved. They get all 64 given examples right, plus 1000 fresh random inputs per tag (8000 total), all exact match. Tag t is routed to expert slot t in both layers; slots 8–11 are left empty, and attention heads 1–3 in both layers are all zeros.

## Rules I inferred
- **T0:** copy the input unchanged.
- **T1:** reverse it.
- **T2:** swap each adjacent pair (x2 x1 x4 x3 …).
- **T3:** shift each letter forward by 3, wrapping (z→c).
- **T4:** add 1 to each digit, mod 10.
- **T5:** running maximum: y_j = max(x1..x_j).
- **T6:** rotate right by one: x8 x1 … x7.
- **T7:** double each digit, mod 10.

Each output y_j comes from a source position that depends on the tag (or, for T5, the largest digit so far), then a symbol map that also depends on the tag. Layer 0 works out where to look, layer 1's attention fetches that token, and layer 1's expert applies the symbol map.

## Residual-stream layout (256 dims, 204 used)
| dims | name | contents |
|---|---|---|
| 0–50 | TOK | one-hot of the token id (`tok_emb` = identity) |
| 51–69 | POS | one-hot of the position (`pos_emb` = identity) |
| 70–81 | TAG | one-hot of the tag T0..T11, written by layer-0 attention |
| 82–100 | Q[s] | how strongly layer 1 should attend to position s (written by layer-0 experts) |
| 101 | QV | how much layer 1 should prefer larger digits (used by T5) |
| 102–152 | F | one-hot of the fetched token (written by layer-1 attention) |
| 153–203 | OUT | output logits (written by layer-1 experts); `W_out` reads OUT through an identity map, `b_out` = 0 |

Positions: BOS=0, tag=1, x_i=i+1, SEP=10. Output y_j is predicted at position p=9+j.

## Layer 0
- **Attention head 0 (copies the tag):** the query is a constant from `bq[0]`=1. The key is 240 for tag tokens (ids 3–14), giving a score of 30 after the 1/8 scaling. The value is the tag one-hot, which `Wo` writes into TAG.
- **Router:** `L0_Wr[TAG+t, t] = 20`. That makes the gate about 1 − 2e-8.
- **Expert t (writes the query):** `W1[t][POS+9+j, j] = 1`, so hidden unit j fires only at position 9+j. `W2[t][j, Q:Q+20]` holds the query vector for output j:
  - **Copy tasks:** Q[src+1] = 30, everything else 0. The source index src(j) is j for T0/T3/T4/T7, 9−j for T1, j xor-pair for T2, and j−1 (with 1→8) for T6.
  - **T5:** Q[s] = −300 except for positions 2..j+1, where it is 0, and QV = 10.

## Layer 1
- **Attention head 0 (generic lookup):** the query is Q/QV with `Wq` scaled by 8. The key is the POS one-hot, plus a digit-value feature (1+v for digit v) that pairs with QV. The value is the TOK one-hot, which `Wo` writes into F.
  - This head runs for every tag. A copy query picks out one position. The T5 query blocks every position outside x1..x_j, then picks the largest digit; ties are the same symbol, so they don't matter.
- **Router:** `L1_Wr[TAG+t, t] = 20`.
- **Expert t (symbol map):** `W1[t][F+tok, tok] = 1` and `W2[t][tok, OUT+map_t(tok)] = 10`. The map is the identity except for T3 (+3 letters), T4 (+1 mod 10) and T7 (×2 mod 10).

## How to edit or add a tag (e.g. T8)
Only that tag's slot needs changing:
1. Set `L0_Wr[78, 8] = 20` and `L1_Wr[78, 8] = 20` (TAG+8 = 78).
2. Fill `L0_W1[8]` / `L0_W2[8]` with the query for each output position j.
3. Fill `L1_W1[8]` / `L1_W2[8]` with the token→output map.

Two limits for new tags:
- **Shared parts stay as they are:** the shared attention, embeddings and `W_out` don't need changing. Layer-0 attention already copies T8–T11 into TAG.
- **Fetch types:** layer 1 can only fetch one token per output, either from a fixed position or the largest digit in a range of positions. A rule that needs more than that would need another attention head.