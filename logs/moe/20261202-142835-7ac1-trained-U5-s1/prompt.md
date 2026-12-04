You are editing the weights of a small Mixture-of-Experts transformer whose weights were trained by gradient descent on these tasks (they were not written by hand, and there is no documentation). It currently handles task tags T0, T1, T2, T3, T4, T5, T6, T7.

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

## The update

A new tag, T10, is being added. Here are 8 examples of it (the rule is not stated; work it out):

```
T10 s w k e w r c s > t d s x f l x t
T10 f z n g q a j p > q k b r h o a g
T10 w f b a z v y o > p z w a b c g x
T10 x c e d f n s v > w t o g e f d y
T10 s m q e s j r l > m s k t f r n t
T10 f w l i x g p q > r q h y j m x g
T10 y o g f w e a x > y b f x g h p z
T10 c q v s m c n m > n o d n t w r d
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
T1 g e e v c y t a > a t y c v e e g
T1 o t c x d e s x > x s e d x c t o
T1 t p i d u s f i > i f s u d i p t
T1 e x x d a n w z > z w n a d x x e
T1 d p c m n e n v > v n e n m c p d
T1 d d h b i g e d > d e g i b h d d
T1 w g t x n b a k > k a b n x t g w
T1 d s a q p j z k > k z j p q a s d
T2 i n j f f k v v > n i f j k f v v
T2 u k f p t v x l > k u p f v t l x
T2 r p j x q r t f > p r x j r q f t
T2 p c f d b d a c > c p d f d b c a
T2 o v x b y g i f > v o b x g y f i
T2 w q c c b i t g > q w c c i b g t
T2 k u k b n z k i > u k b k z n i k
T2 y d u x j w o e > d y x u w j e o
T3 h c d z f f e r > k f g c i i h u
T3 p j j n h z i c > s m m q k c l f
T3 u x o p n s g e > x a r s q v j h
T3 g u g x b r s e > j x j a e u v h
T3 s p i r u x d w > v s l u x a g z
T3 i f b x c q r z > l i e a f t u c
T3 y d b h u z n i > b g e k x c q l
T3 t y a c m s b h > w b d f p v e k
T4 1 1 1 8 2 6 5 5 > 2 2 2 9 3 7 6 6
T4 4 3 7 2 4 1 1 1 > 5 4 8 3 5 2 2 2
T4 1 4 7 0 5 0 1 0 > 2 5 8 1 6 1 2 1
T4 8 1 2 3 9 2 7 9 > 9 2 3 4 0 3 8 0
T4 8 0 4 3 6 5 2 9 > 9 1 5 4 7 6 3 0
T4 1 7 1 0 0 3 8 7 > 2 8 2 1 1 4 9 8
T4 9 4 8 8 3 5 3 4 > 0 5 9 9 4 6 4 5
T4 5 6 3 9 5 5 9 6 > 6 7 4 0 6 6 0 7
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

`examples` holds the 8 new examples followed by the regression examples. You are graded on 1000 unseen inputs for T10 and on all the other tags. Save the final weights, then reply with a short note of what you changed.
