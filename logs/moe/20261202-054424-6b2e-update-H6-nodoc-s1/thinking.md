I'm working out the T8 rule by matching letter pairs, and the first examples look like a +11 shift. One case doesn't fit cleanly yet, so I'm checking it again.

The shift isn't constant, but it does seem to depend on the first symbol of each example. Checking the other examples, the first letter's value matches the shift every time, so the rule looks like each letter moves by the value of the first letter. Next I want to see how the existing experts are built in the code.



---

I'm checking whether T8 still just copies like T0. Next I want to see how the residual stream is laid out, so I'll look at which embedding dimensions are actually in use.



---

The input encodes tokens as one-hot vectors over dimensions 0 to 50 and positions as one-hot over dimensions 51 to 69. Next I'm turning to the layer 0 attention.



---

I'm working out how the first layer's attention head pulls the tag into a one-hot encoding, with the router reading the first eight tag dimensions. I'm also guessing that the layer-0 experts build a pointer to the source position, and that the layer-1 head then reads the token at that pointer and the layer-1 experts map the result to the output.

Next I'm checking the W_out rows against the layer-0 experts.



---

Without a tag set among dims 70 to 77 (T8), every router logit is zero, so the gate is uniform at 1/12 and argmax lands on expert 0. I'm wondering whether T8 still copies correctly when it gets the T0 expert, maybe because of thresholds. Next I'll check the layer 0 expert mapping, where positions 61 to 68 feed pointer dims 84 to 91.

I'm going to print the expert 0 output alongside the others to compare them.



---

I'm checking the layer 1 attention heads, with head 0 matching queries against key positions to read the token. I also want to look at the per-head Wq and Wk weights and the layer 1 experts, since the T5 expert there is unusually large and may be using other heads.



---

I'm checking whether layer 1's expert feeds the output directly, since W_out only reads dims 152 through 202. For T8, the routing is uniform and sends everything to expert 0 at gate 1/12, so the output is a copy that argmax can still read. Next I want to confirm that W_out maps 152+i to token i, which looks like an identity mapping.

I'm weighing whether layer 1 can reach x1 at all, since the FFN only sees one position. Attention is the only cross-position path, so I'd need to edit an attention head, and heads 1 through 3 in layer 1 look unused. Another option is to have layer 1's head 0 split its attention across the pointer position and position 2.

I'm considering whether a sum of two one-hot inputs could work, since addition mod 26 is symmetric. The catch is that an MLP over all unordered pairs needs about 351 hidden units, more than the 256 I have.

I'm looking at whether a sum of two one-hot inputs, each scaled differently by attention, lets the MLP tell the pair apart. Modular addition from that input still looks like it needs a lot of hidden units, more than I have, so I'm trying a Fourier-style construction instead.

I'm still stuck on the same constraint: the layer-1 expert only sees one position, so x_j has to be fetched in layer 0 as well. I'm considering whether layer 0's spare attention heads could pull in both the pointer token and x_1 so the expert has both available.

I'm working out a position-relative attention pattern so each position at 10 through 17 can pull in the token from position p-8, and I'm thinking about whether the layer-0 expert could do part of the work as well.

I'm thinking about replacing the pairwise lookup with a numeric encoding: map each one-hot input to its scalar index, so the sum a+b becomes a single linear value. Then the mod-26 step only needs bump functions built from a few ReLUs per integer, which fits within the hidden-unit budget.

I'm working out how to get the sum of two token positions into a single scalar, so the mod-26 step reduces to about 53 ReLU bumps. I still need to find a place for x_1 in layer 1, since attention is the only path that brings in a second position.

I'm considering a simpler variant: rather than adding a new attention head, extend layer 0's head 0 so it also carries the value at position 2 alongside the tag at position 1, which would let a single head deliver both.

I'm now considering a different route: since a new attention head would be needed to fetch x_1 at a fixed position, I could instead have layer 1's head 0 attend to both the pointer position and position 2. That blends the two one-hot tokens into the same subspace, and a single linear map over that blend gives a scalar of the sum, which is enough for the mod-26 step.

I'm checking that the pointer at layer 0 for T8 can fetch both position j+1 and position 2 at once, with equal weights so the softmax splits them evenly. If that holds, the layer-1 expert only needs a linear map to a scalar, which makes the mod-26 step simple.

I'm checking how the T8 tag gets written into the residual stream at layer 0, and whether head 0's attention to position 1 is strong enough that the tag value carries through. I also want to confirm the gates saturate near 1 so the expert outputs aren't diluted, and that position 9 is the one predicting y1 at position 10.

I'm settling the position mapping: the SEP token at position 10 predicts y1, and x_j sits at position j+1. So the layer-0 expert for T8 should add a pointer to position 2 for positions 10 through 17, which means the layer-1 vector ends up as e_{x1}, and doubling its scalar gives 2x1.

Now I'm setting the layer-1 expert's scalar readout: it doubles the attention-blended letter value to get the sum, then uses 53 ReLU bumps to recover the sum mod 26 as a one-hot output.

I'm checking the output scale next, so I'll see how big expert 0's output gets and what W_out does with it. I'm also making sure nothing else writes to dims 152 through 202 before the final layer, and that the hidden ReLUs only matter at the T8 positions. I'm leaning toward a magnitude of M=10 for the logits, which gives a clear margin over the zero logits of the other letters.

I'm checking how much the T8 tag in dimension 78 comes through layer 0's head 0, and I'll set the router for that tag in both layers to send it to expert 8.



---

I'm checking the score at position 1, which works out to 240/8 = 30. With dim 78, the value is roughly 1 at every position from 1 onward. Now I'll build it.



---

I'm checking the boundary case where t is 51: it only matters when c is 25, which pushes t+1 to 52. Since s never exceeds 50, I don't need tri(51), so I'll skip any t above 50.



---

I'm checking whether expert 8 is actually getting routed to, since the outputs look like a copy of something else. I'm working through the dimension mapping for the T0 and T8 tokens, and the T8 slot does come out to dim 78 as I expected. I'm now wondering whether the check is reading the global weights instead of the ones passed in, or whether the forward pass is just using fewer experts than I assumed.

I'm going to step through the forward pass with route logging on, so I can see which experts actually get selected for these tokens.



---

I'm checking why layer 1 routing is still zero, and I'm going through what the layer 1 router reads: dims 70 to 78. Layer 0 expert 8 doesn't seem to be the cause, since that expert writes to dims 84 to 91. I'm wondering whether the L1 router weights were actually saved after I edited them.

I'm still chasing the zero routing at layer 1, so I'll compute the layer 1 hidden state by hand and check the router logits directly. The expert 0 mix looks like it's taking all the weight, which is why the prediction keeps coming out as the input.



---

I'm checking why L1_Wr isn't set. My guess is that L0_Wr and L1_Wr might share the same array object in the weights dict, though the per-key copy should rule that out. I also remember that the assignment to w['L1_Wr'][78,E] at the end of the first cell errored before it ran.

Right, so the assignment I wrote at the end of the first cell never ran, since the error stopped it before it reached that line.



---

I'm going to run a quick check on the other tags too: comparing outputs between the original and new weights on random inputs for tags 0 through 7, and confirming tags 9 through 11 are untouched. Since my edits only affect expert 8 and router row 78, and that dimension is zero for every tag except T8, those outputs should match. I'll run it to be sure, then save.



---

I'm guessing the tags are integers and the inputs might be token ids rather than character lists, since passing a list of chars to generate failed earlier. I'll skip generate and call the forward pass directly instead.



---

The weights loader returned something that looks off, possibly in the keys. I'll check what keys it actually produced.



---

I'm wondering whether `examples` got changed, but it looks fine. The real problem is that I overwrote the global `L` earlier with a string, and `generate` probably still expects it to be the layer count, so I need to work out what `L` originally was.

I'm still not sure what `L` originally held, so I'll look at the generate code to see whether it uses `L` as a sequence length or a layer count.



---

I'm checking whether the variables I've defined, like `E`, `M`, and `r`, might clash with names that the forward pass depends on. The forward functions are NL, H, DH, and _softmax, and none of my definitions overwrite them, so there's no conflict.

