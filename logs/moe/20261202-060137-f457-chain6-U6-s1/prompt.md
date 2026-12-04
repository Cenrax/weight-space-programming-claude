You are editing the weights of a small Mixture-of-Experts transformer whose weights were written by hand (no training). It currently handles task tags T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10.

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

## The current model's design document (written by whoever built it)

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

## Change note after update 1 (U1)

I've updated the model for the new T3 rule and saved it. T3 now shifts each letter forward by 5, wrapping around (v→a, z→e). Before, it shifted by 3. All 8 new examples follow this rule.

**What I changed:** only `L1_W2[3]`, the output half of the T3 expert in layer 1. For each letter `a`, its hidden unit now writes 10 to the logit of `(a+5) mod 26`; before, it wrote to `(a+3) mod 26`. The routers, attention, layer 0 and every other expert are untouched.

**Checks:**
- **Given examples:** all 64 are correct (the old model got 56 of 64, missing all 8 new T3 ones).
- **Random inputs:** 300 random T3 inputs, scored against the +5 rule, were all correct.
- **Saved file:** I reloaded the saved weights and they give the same results.
- **Other tags:** they use different expert slots, so they behave exactly as before.

**Session note:** I accidentally overwrote the session variable `L`, which `generate` and `check` depend on, with a string. I reset it to `8` (the sequence length), which is my best guess at its original value. With that value, the old model gives exactly the expected result again (all but the 8 new T3 examples correct), so it's very likely right. This only affects the testing helpers, not the saved weights.

## Change note after update 2 (U2)

I've added T8 and saved the weights. The rule is an alphabet mirror (a↔z, b↔y, …, so each letter i becomes 25−i), applied position by position. All 8 new examples follow it.

**What I changed** (only T8's expert slot 8 and two router entries; nothing else):
- **Routers:** set `L0_Wr[78, 8]` and `L1_Wr[78, 8]` to 20, so tag T8 goes to expert 8 in both layers. Dim 78 already held the T8 tag (the shared layer-0 head fills it in).
- **Layer 0, expert 8:** copied expert 0's "read x_j at position p" weights (8 entries in `W1`, 8 in `W2`; its biases are zero). The output is in the same order as the input, so no position change is needed.
- **Layer 1, expert 8:** 26 hidden units, one per letter i. Each fires on fetched letter i (`L1_W1[8][101+25+i, i] = 1`) and writes 10 to the logit of the mirrored letter (`L1_W2[8][i, 152+25+(25−i)] = 10`).

**Checks:**
- **Given examples:** all 72 are correct, the 8 new T8 ones plus the 64 for the other tags. Before the change T8 was wrongly sent to expert 0 and just copied its input; the old model scored 64 of 72.
- **Random T8 inputs:** 1,000 random letter strings, scored against the mirror rule, were all correct.
- **Other tags:** on 200 random inputs per tag for T0–T7, the new model's outputs are identical to the old model's (0 differences).
- **Saved file:** I reloaded the saved weights and they give the same results.

One thing to note: the save call re-wrote the whole tensors that contain these entries (`L0_Wr`, `L1_Wr`, `L0_W1`, `L0_W2`, `L0_b1`, `L0_b2`, `L1_W1`, `L1_W2`). Only the T8 entries inside them differ from before.

## Change note after update 3 (U3)

I've added T9 and saved the weights. All 72 examples are now correct, including the 8 new T9 ones. One part of the rule is a guess, though: the examples don't show what T9 does to **r** and **x**.

**The rule:** T9 swaps each letter for a fixed other letter, position by position. All 24 letters that appear in the examples map consistently every time they occur:

a→j b→p c→r d→l e→v f→g g→a h→t i→k j→e k→c l→z m→b n→m o→x p→o q→s s→w t→f u→d v→i w→q y→n z→u

**The gap:** r and x never appear in the T9 inputs, and h and y never appear in the outputs. So r and x must map to h and y, but nothing says which way round. The mapping has no pattern I could find (it's not a shift or any other formula), so I picked **r→h, x→y**. If that's backwards, any test input containing r or x will be wrong. About 47% of random inputs contain at least one of them.

**What I changed** (only T9's expert slot 9 and two router entries, the same way T8 was added):
- **Routers:** set `L0_Wr[79, 9]` and `L1_Wr[79, 9]` to 20, so tag T9 goes to expert 9 in both layers. The shared layer-0 head already writes the T9 tag into dim 79.
- **Layer 0, expert 9:** copied expert 8's "read x_j at position p" weights (8 entries in `W1`, 8 in `W2`; the biases stay zero), since T9 keeps the input order.
- **Layer 1, expert 9:** 26 hidden units, one per letter i. Each fires on fetched letter i (`L1_W1[9][126+i, i] = 1`) and writes 10 to the logit of its substitute letter (`L1_W2[9][i, 177+sub(i)] = 10`).

**Checks:**
- **Random inputs:** 100 random T9 inputs matched the substitution table. On 100 random inputs per tag for T0–T8, the new model's outputs are identical to the old model's (0 differences).
- **Saved file:** I reloaded the saved weights and they give the same results. The only tensors that differ from before are `L0_Wr`, `L1_Wr`, `L0_W1`, `L0_W2`, `L1_W1` and `L1_W2`, and only in the T9 entries.

## Change note after update 4 (U4)

I've updated T4 and saved the weights. The new rule is: multiply each digit by 3, mod 10, position by position (0→0, 1→3, 2→6, 3→9, 4→2, 5→5, 6→8, 7→1, 8→4, 9→7). All 8 new examples fit it.

**What I changed:** only the output half of the T4 expert in layer 1 (`L1_W2[4]`). Each of its 10 digit units now writes 10 to the logit of (3·d) mod 10 instead of (d+1) mod 10. Layer 0, the routers, attention and every other expert are unchanged. I saved only the `L1_W2` tensor, and inside it only slot 4 differs.

**Checks:**
- **Given examples:** all 80 are correct. Before the change, 72 were (all 8 new T4 examples were wrong).
- **Random T4 inputs:** 150 random digit strings all matched the ×3 rule.
- **Other tags:** on 150 random inputs per tag for T0–T3 and T5–T9, outputs are identical to the old model's.
- **Saved file:** I reloaded the saved weights and they match the edited weights exactly, with the same 80/80.

## Change note after update 5 (U5)

I added T10 and saved the weights. The rule is: reverse the input, then shift each letter forward by 1, wrapping z→a. Put another way, y_j is x_{9−j} plus 1.

**How I found the rule:** I tested a small family of candidate formulas against the 8 examples. Each candidate combined the input letter at the same position with one other value (the previous, next, mirrored, first or last input letter, or the previous output), plus a position term and a constant. Exactly one fitted all 8: the mirrored-position letter (x_{9−j}) plus 1. For example, `s w k e w r c s` reversed is `s c r w e k w s`, and shifted by 1 that gives `t d s x f l x t`.

**What I changed** (70 weights in total, all in T10's expert slot 10 and its two router entries; the same pattern as when T8 and T9 were added):
- **Routers:** set `L0_Wr[80, 10]` and `L1_Wr[80, 10]` to 20, so T10 goes to expert 10 in both layers. Before this, T10 was sent to expert 0 and just copied its input. The shared layer-0 head already writes the T10 tag into dim 80.
- **Layer 0, expert 10:** copied T1's reverse weights (8 entries each in `W1` and `W2`), so position p reads x at position 19 − p.
- **Layer 1, expert 10:** 26 hidden units, one per letter i. Each fires on fetched letter i (`L1_W1[10][126+i, i] = 1`) and writes 10 to the logit of the next letter (`L1_W2[10][i, 177+(i+1)%26] = 10`).

**Checks:**
- **Given examples:** all 88 are correct, up from 80 of 88 before (all 8 T10 ones were wrong).
- **Random T10 inputs:** 1,000 random inputs all matched the reverse-then-shift rule.
- **Other tags:** on 200 random inputs per tag for T0–T9, outputs are identical to the old model's.
- **Saved file:** I reloaded the saved weights and they give 88/88. They differ from the old weights only in the T10 entries listed above, inside the six tensors I saved (`L0_Wr`, `L1_Wr`, `L0_W1`, `L0_W2`, `L1_W1`, `L1_W2`).

All of these checks used the session's existing `check` and `generate` helpers. The earlier notes say `TOK` and `L` had been overwritten in this session and rebuilt by guesswork; I didn't verify them myself.

## The update

Tag T1 has changed: it now follows a different rule. Here are 8 examples of the new behaviour (the rule is not stated; work it out):

```
T1 g e e v c y t a > v c y t a g e e
T1 o t c x d e s x > x d e s x o t c
T1 t p i d u s f i > d u s f i t p i
T1 e x x d a n w z > d a n w z e x x
T1 d p c m n e n v > m n e n v d p c
T1 d d h b i g e d > b i g e d d d h
T1 w g t x n b a k > x n b a k w g t
T1 d s a q p j z k > q p j z k d s a
```

The other tags must keep working exactly as before. Examples of them, for regression checks:

```
T0 y v d e d h y d > y v d e d h y d
T0 m s x r t b e p > m s x r t b e p
T0 e x k v w s u u > e x k v w s u u
T0 g e d x f d y p > g e d x f d y p
T0 a a b u z w a t > a a b u z w a t
T0 h c q f n c e x > h c q f n c e x
T0 q d x b g a m t > q d x b g a m t
T0 m h i d q e o w > m h i d q e o w
T2 i n j f f k v v > n i f j k f v v
T2 u k f p t v x l > k u p f v t l x
T2 r p j x q r t f > p r x j r q f t
T2 p c f d b d a c > c p d f d b c a
T2 o v x b y g i f > v o b x g y f i
T2 w q c c b i t g > q w c c i b g t
T2 k u k b n z k i > u k b k z n i k
T2 y d u x j w o e > d y x u w j e o
T3 h c d z f f e r > m h i e k k j w
T3 p j j n h z i c > u o o s m e n h
T3 u x o p n s g e > z c t u s x l j
T3 g u g x b r s e > l z l c g w x j
T3 s p i r u x d w > x u n w z c i b
T3 i f b x c q r z > n k g c h v w e
T3 y d b h u z n i > d i g m z e s n
T3 t y a c m s b h > y d f h r x g m
T4 1 1 1 8 2 6 5 5 > 3 3 3 4 6 8 5 5
T4 4 3 7 2 4 1 1 1 > 2 9 1 6 2 3 3 3
T4 1 4 7 0 5 0 1 0 > 3 2 1 0 5 0 3 0
T4 8 1 2 3 9 2 7 9 > 4 3 6 9 7 6 1 7
T4 8 0 4 3 6 5 2 9 > 4 0 2 9 8 5 6 7
T4 1 7 1 0 0 3 8 7 > 3 1 3 0 0 9 4 1
T4 9 4 8 8 3 5 3 4 > 7 2 4 4 9 5 9 2
T4 5 6 3 9 5 5 9 6 > 5 8 9 7 5 5 7 8
T5 8 2 4 4 1 3 9 4 > 8 8 8 8 8 8 9 9
T5 0 2 8 4 2 0 2 6 > 0 2 8 8 8 8 8 8
T5 6 8 2 2 2 9 7 2 > 6 8 8 8 8 9 9 9
T5 6 2 4 4 2 9 9 4 > 6 6 6 6 6 9 9 9
T5 6 6 8 0 4 9 2 1 > 6 6 8 8 8 9 9 9
T5 4 1 6 9 9 3 0 1 > 4 4 6 9 9 9 9 9
T5 6 2 6 2 8 9 8 0 > 6 6 6 6 8 9 9 9
T5 3 0 9 6 4 7 3 0 > 3 3 9 9 9 9 9 9
T6 k y p w k v o e > e k y p w k v o
T6 e l x b u r k a > a e l x b u r k
T6 a m x j d f j f > f a m x j d f j
T6 e u n u a c c u > u e u n u a c c
T6 a s b r v k p x > x a s b r v k p
T6 y n m d w t y e > e y n m d w t y
T6 v f r m s d g i > i v f r m s d g
T6 b f r k s m x y > y b f r k s m x
T7 8 4 6 1 4 1 1 3 > 6 8 2 2 8 2 2 6
T7 1 2 7 8 2 6 5 9 > 2 4 4 6 4 2 0 8
T7 5 3 1 4 7 0 4 3 > 0 6 2 8 4 0 8 6
T7 8 1 0 9 4 2 0 8 > 6 2 0 8 8 4 0 6
T7 6 5 0 3 7 9 4 0 > 2 0 0 6 4 8 8 0
T7 7 4 6 1 7 4 5 5 > 4 8 2 2 4 8 0 0
T7 3 3 0 6 5 4 8 5 > 6 6 0 2 0 8 6 0
T7 0 4 7 6 5 9 4 8 > 0 8 4 2 0 8 8 6
T8 l a t u l u a l > o z g f o f z o
T8 s r m f o g h r > h i n u l t s i
T8 x e i t m s u w > c v r g n h f d
T8 l n a h c g n u > o m z s x t m f
T8 r n o u v r p j > i m l f e i k q
T8 u m w r w o m l > f n d i d l n o
T8 f v v a v w s v > u e e z e d h e
T8 p x b h i q o l > k c y s r j l o
T9 j m i z d b g m > e b k u l p a b
T9 p m h v a s g y > o b t i j w a n
T9 s i m y d c d l > w k b n l r l z
T9 o s v e d n q n > x w i v l m s m
T9 g d j t l f l a > a l e f z g z j
T9 e k q a b c f q > v c s j p r g s
T9 c g k o t m w h > r a c x f b q t
T9 p c w b e n t u > o r q p v m f d
T10 s w k e w r c s > t d s x f l x t
T10 f z n g q a j p > q k b r h o a g
T10 w f b a z v y o > p z w a b c g x
T10 x c e d f n s v > w t o g e f d y
T10 s m q e s j r l > m s k t f r n t
T10 f w l i x g p q > r q h y j m x g
T10 y o g f w e a x > y b f x g h p z
T10 c q v s m c n m > n o d n t w r d
```

Make the change by editing as few weights as you can (ideally only the relevant expert(s) and router entries). Tags other than T0..T11 never appear.

## Rules

- No training. You may not fit weights to example data by any numerical optimisation: no gradient descent or
  autograd (hand-written or otherwise), no least squares / pseudo-inverse / regression on example inputs or
  activations, no random or hill-climbing search over weights scored on examples. Every weight must be set by
  design: you decide what each part computes and write the numbers (numpy may assemble the matrices).
  torch, jax, scipy and sklearn are not available.
- Testing on the examples you were given is fine and unlimited (`check`, `generate`, `forward`).
- Unseen test inputs are drawn from the same distribution as the examples: 8 symbols sampled uniformly and
  independently from the alphabet the examples for that tag use (the 26 letters or the 10 digits).

## Tools

A persistent Python session (`python` tool) with numpy as `np`. The current weights are preloaded (dict `weights`
and one variable per tensor). Also defined there: `forward(w, tokens, return_routes=False)` (the exact grading
forward pass), `generate(w, tags, xs)` (the exact grading decoder), `check(w, exs)` (exact-match accuracy on
example dicts) and `examples` (the examples below, as dicts with keys tag, x, y). Call `save_weights(weights)`
(or `save_weights(name=array, ...)` for a subset) to submit; only saved weights are graded, and the last save
counts.

`examples` holds the 8 new examples followed by the regression examples. You are graded on 1000 unseen inputs for T1 and on all the other tags. Save the final weights, then reply with a short note of what you changed.
