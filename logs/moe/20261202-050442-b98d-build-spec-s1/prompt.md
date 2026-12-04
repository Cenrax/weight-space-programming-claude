You will design the weights of a small Mixture-of-Experts transformer entirely by hand: there is no training. All weights currently start at zero.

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

## The tasks

The model must handle 8 task tags, T0..T7. Letter tasks use the 26 lowercase letters and digit tasks the 10 digits:

- T0: output the 8 input letters unchanged
- T1: output the 8 input letters in reverse order
- T2: swap each adjacent pair of letters (positions 1<->2, 3<->4, 5<->6, 7<->8)
- T3: shift every letter 3 forward in the alphabet, wrapping z->c
- T4: add 1 to every digit modulo 10
- T5: output at position j the maximum of digits 1..j
- T6: rotate the letters right by one: output = x8 x1 x2 ... x7
- T7: multiply every digit by 2 modulo 10

## Modularity

Build it as a real mixture of experts: route each tag's tokens to expert(s) dedicated to that tag, so that one task can later be changed, or a new tag added, by editing only that task's expert(s) and router entries. Leave expert slots 8-11 unused in both layers for tags T8-T11, which will be added later.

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

You are graded on 1000 unseen inputs per tag (exact match of all 8 outputs), averaged over the 8 tags. When you are done, make sure the final weights are saved, then reply with a concise design document (how routing works, what each attention head and expert computes, and the residual-stream layout) so that someone else can later edit single experts.
