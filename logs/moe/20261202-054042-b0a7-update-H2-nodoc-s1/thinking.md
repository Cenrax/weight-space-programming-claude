I'm starting by looking at the environment to pin down the T8 rule. I'm checking the example pair x = 4077 4804 → y = 4741 2844, and noticing that the last digit of y matches the last digit of x, then wondering whether the rule involves suffix sums taken mod 10.

I've confirmed the digit-sum pattern: each output digit is the sum of a digit and its right neighbor mod 10, with the last digit unchanged. I checked it on the second example too, and it holds. Now I'm looking at the other transformations in the model to see how they fit together.



---

The model is currently outputting copy for T8, probably the default. Next I want to work out how the embeddings and structure fit together in detail.



---

I'm taking the values as 1.0 for now, since they presumably come from the token embeddings. Next I'll move on to attention layers 0 and 1 and check where the nonzero entries sit.



---

I'm working through how the tag positions map to the one-hot dimensions, with the first layer's attention reading from the start-of-sequence position, and then the expert picks which source position to read.

Checking the expert gates now: with T8 all router logits are equal, so the uniform softmax and argmax fall back to expert 0 at gate 1/12. For T8 I need y_j = x_j + x_{j+1}, which means reading source positions p-8 and p-7 for each output position. I'm going to look at layer 0 expert 0 and the layer 1 doubling expert to see how they handle the reads.



---

I'm working out the pointer mechanism: the dimensions encode query position q, so position p in 10..17 points back to p-8. The gate saturates near 1 because the logit 20 dominates, so the query score comes through cleanly. Now I'm checking the off-by-one at the separator: whether y_j is predicted at position 9+j.

I'm checking the positions: SEP sits at position 10, so y1 is predicted there and y8 lines up with position 17. For the T8 pointer I need x_j at p-8 and x_{j+1} at p-7, and at the last step that lands on SEP, which contributes nothing, so y8 is just x8. I'm also considering a second attention head in layer 1 as a second pointer, which would mean finding dimensions that aren't already in use.

Now I'm weighing whether a second attention head in layer 1 could carry a second pointer, or whether averaging two tokens through head 0 would be cleaner, since the extra head risks writing noise into dimensions that other parts read.

Now I'm weighing whether a separate attention head would keep the change cleaner, or whether averaging the two pointer tokens in head 0 could work, since a second head would leave the new dimensions with value-average noise and only the single-head version stays confined to expert 8.

Now I'm checking whether averaging the two pointer tokens through head 0 keeps the change confined to expert 8, since that would avoid adding a second head.

Now I'm wiring the tag-8 router entries into layers 0 and 1, and I'm setting up expert 8's hidden units to read the attended digit pairs.

I'm settling on a single-head approach: averaging the two pointer tokens through head 0 so the change stays inside the layer-1 expert, and I'm sorting out how to tell a true pair from a doubled digit, since both currently produce the same activation.

I'm settling on the sum: a hidden unit can read a+b as a single linear value from the doubled digit encoding, and then bump functions over that integer can produce the mod-10 output.

I'm working out the output side now: the sum s becomes a scalar, and a set of bump units over it can produce a one-hot over the mod-10 classes. For the last step, y8 reduces to just x8, since the SEP token adds nothing. I still need to check what W_out reads and how the existing experts write their results.

Now I'm checking how W_out reads the layer-1 output and how expert 4 writes its result, since the T0 expert's weights don't amount to a straight copy.



---

Checking whether the logits come out as zeros, with argmax landing on PAD, against the earlier check that showed a copy. With uniform routing, expert 0 gets selected at gate 1/12. Next I'm setting up the layer-0 expert 8 weights: copying W1 rows 61–68 into hidden units 10–17, and mapping each hidden unit to its output pair in W2.

Now I'm checking the layer-1 expert's output: its hidden units take a relu of the weighted sum minus each threshold, and a triangular combination of neighbouring units sets the output dimension, scaled by 10. Attention scores of 32 versus 0 leave the competing weights negligible, and the router softmax is essentially saturated, so float32 is enough here. The layer-1 query only reads the pointer dimensions, and the layer-0 router at those positions gets its one-hot tag from attention.



---

I'm going to check that the other tags behave the same as the original model, comparing outputs from the weights and w on random inputs for tags 0 through 7, and maybe 9 to 11 too.

