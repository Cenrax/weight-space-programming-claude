I built the weights by hand and saved them (save #1). No examples were provided (`examples` was empty), so I wrote my own reference for each task and tested on 300 random inputs per tag (2,400 in total). All 8 tags scored 100% exact match, with every token right.

Two things to know about the tools:
- **Input format:** `check` and `generate` expect the tag as an integer (0–7), not the string "T3".
- **Globals I overwrote:** I accidentally replaced the session globals `TOK` (the token-to-id dict) and `L` (= 8) that `generate` depends on. I rebuilt both from the vocabulary listed in the task. Tests ran fine after that, but I can't be sure the rebuilt values match the originals exactly.

Each output is decided with a logit margin of about 0.9 over the next-best token. Every step works on one symbol at a time with fixed lookup tables, so I expect the same accuracy on unseen inputs.

# Design document

## Residual-stream layout (D = 256; dims 203–255 are unused)
| dims | name | written by | content |
|---|---|---|---|
| 0–50 | TOK | `tok_emb` (identity) | one-hot of the current token |
| 51–69 | POS | `pos_emb` (identity) | one-hot of the position (0–18) |
| 70–81 | TAG | L0 head 0 | one-hot of the task tag T0..T11 (TOK 3+t → TAG t) |
| 82–100 | QPOS | L0 experts | one-hot of the **source position** to read from |
| 101–151 | FET | L1 head 0 | one-hot of the token fetched from the QPOS position |
| 152–202 | OUT | L1 experts | output logits; `W_out` copies OUT[i] → logit i (identity), `b_out` = 0 |

Sequence positions: 0 = BOS, 1 = tag, 2–9 = x1..x8, 10 = SEP, 11–18 = y1..y8. At position p (10–17) the model predicts y_j with j = p − 9.

## Layer 0
- **Head 0 (tag broadcast):** the query bias in head dim 0 is 8, and the key is 40·POS[1], so every position attends almost entirely to position 1. The value maps TOK[3+t] → head dim t, and `Wo` maps head dim t → TAG[t]. All 12 tags T0..T11 are already wired, so new tags need no attention changes. Heads 1–3 are all zero.
- **Router (`L0_Wr`):** Wr[TAG+t, t] = 30 for t = 0..7. A token with tag t goes to expert t with gate ≈ 1. Rows and columns for experts 8–11 are zero. BOS has no tag, so it goes to expert 0; this is harmless.
- **Expert t (source position):** hidden unit p = relu(POS[p]) for p = 10..17, and W2[t][p, QPOS + f_t(p)] = 1. With j = p − 9, the read position f_t(p) is:
  - T0, T3, T4, T5, T7: j+1 (read x_j)
  - T1: 10−j (read x_{9−j})
  - T2: j+2 if j is odd, j if j is even (adjacent swap)
  - T6: 9 if j = 1 (read x8), otherwise j (read x_{j−1})

## Layer 1
- **Head 0 (fetch):** Wq maps QPOS[i] → head dim i with weight 8, and Wk maps POS[i] → head dim i with weight 5. This gives a score of 40 at the source position, so attention is effectively one-hot. The value maps TOK[k] → head dim k, and `Wo` maps head dim k → FET[k]. Heads 1–3 are all zero.
- **Router (`L1_Wr`):** the same as layer 0: Wr[TAG+t, t] = 30.
- **Expert t (output mapping), FET → OUT:**
  - **T0, T1, T2, T6:** unit a = relu(FET[letter a]) → OUT[letter a] (identity on letters; 26 units).
  - **T3:** letter a → OUT[letter (a+3) mod 26].
  - **T4:** digit d → OUT[(d+1) mod 10].
  - **T7:** digit d → OUT[2d mod 10].
  - **T5 (running maximum):** the expert computes max(fetched x_j, current token). The current token is the previous output y_{j−1}, which equals max(x1..x_{j−1}). There are 110 units, each relu(FET[a] + TOK[b] − 1) with b a digit or SEP, and each writes to OUT[max(a, b)], or OUT[a] when b is SEP (the j = 1 case).

## How to edit or add a task (e.g. T8)
1. **Layer 0:** set `L0_Wr[70+8, 8] = 30`. In `L0_W1[8]` / `L0_W2[8]`, map POS[p] to QPOS[source position] for p = 10..17.
2. **Layer 1:** set `L1_Wr[70+8, 8] = 30`. In `L1_W1[8]` / `L1_b1[8]` / `L1_W2[8]`, map FET (plus TOK if the task needs the previous output) to OUT.

Attention, embeddings and the output layer are shared and should not need changes. To change an existing task, edit only its slot t in both layers.