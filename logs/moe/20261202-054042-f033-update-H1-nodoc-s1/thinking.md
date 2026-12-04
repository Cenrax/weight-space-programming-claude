I'm going to begin by looking at the environment and working out what the T8 rule is. The examples pair each letter with a shift: the positions move forward by 1, 2, 3, and so on, wrapping around the alphabet, so I'm checking that pattern against the sample pairs.

The rule turns out to be a position-dependent shift: each letter moves forward by its index in the sequence, so the offset grows by one at every step. I'm checking that the formula y_j = x_j + j (mod 26) holds for the sample pairs. Next I want to see how the existing model handles the fixed Caesar shift for T3 and the digit shift for T4, since T3 likely has a shift expert I can compare against.



---

Token T8 is acting like a copy of T0 for now. I want to work out how routing is happening at each layer and position.



---

I'm routing by tag, and experts 8 through 11 are probably unused, maybe just zeros. Next I need to work out the layout of the residual stream, so I'm checking which dimensions of the embeddings are actually in use.



---

I'm working out how the attention head at layer 0 picks up the tag from position 1, and how the position-based experts build a query pointer to choose which source position to read.

I'm checking the remaining weight rows for the tag-8 expert, since only rows 70 to 77 are set and dim 78 still needs a route into expert 8 in both layers. I'm planning the layer-1 expert as a position-dependent shift that reads the copied letter together with the position one-hot, and I still need to confirm the activation scales and the gate magnitude by looking at how expert 3 is built.



---

I'm checking how the T0 copy works at layer 1: the expert 0 output is probably the identity times 10, and the gate comes out near 1 since the routing weight is 20 against a tag value of about 1. I'm also asking whether the attention-copied token survives in the residual stream at 152-202, since the output projection only writes to 101-151 and the W_out read covers 152-202.

I'm settling on routing token 8 to expert 0 at layer 0, since that's the minimal option. For layer 1, I'm laying out the expert 8 hidden units that read the copied letter and the position one-hot, with the position mapping pinned down: SEP sits at position 10 and y1 is predicted there, so position 10 maps to j=1. Before fixing the weights I still need to check how large the copied letter's value actually is in dims 126-151.



---

I'm going to test how robust the copied value's magnitude is by running random inputs through every tag and comparing against the original weights for the other tags, and checking T8 against the rule. I also need to confirm the hidden activation margin holds.



---

I'm weighing whether to represent the tags as strings like 'T0' or as raw token ids, and I'll just try one to see how it goes.



---

I'm wondering whether I can read the source of `generate` through its `__code__` object, but source isn't available that way. Next I'll try `dis` to see the bytecode or check `co_varnames` for the variable names.



---

I've realized my variable L is shadowing the global L, which I had set to 8, because I'd assigned a letters list to it. I need to restore L to 8.

