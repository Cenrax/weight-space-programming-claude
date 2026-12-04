I'm going through a list of transformation tasks, T0 through T7, which include identity, reversal, swapping adjacent pairs, a +3 Caesar shift, incrementing digits mod 10, a prefix maximum, rotating right by one, and doubling digits mod 10.

Checking the digit-doubling example confirms the mod-10 rule holds elementwise. Next I'm working out how to design the model so that each output position copies from a source position determined by the task, with the per-token map applied afterward.

I'm sketching an architecture where layer 0 copies the task tag from position 1 into each output position, so the routing can pick a source position for each output. Layer 1 then fetches the token from that position and applies the per-token map for that task. I still need to check whether the router in layer 0 can work from the tag alone, since only positions 10 to 17 affect the output.

I'm checking how the prefix-max task maps onto positions: y_j comes from the position-9+j prediction, which reads x_1 through x_j. I'm planning to have attention at that position favor the largest digit among those positions, so the softmax picks out the running maximum.

I'm making the prefix-max attention mask work by having the query encode the current target position, so the score subtracts a large penalty on any key past that position. The digit value of each key gets a large positive weight, so the softmax lands on the running maximum.

I'm working out how the tag-times-position combination has to be computed before the attention can use it, since a simple sum of one-hot tag and position vectors can't express the product. The plan is for a layer 0 expert, chosen by the tag, to write a target-position query into the residual stream.

I'm working out how the layer 0 expert for each tag maps the position one-hot to a target-position one-hot, using ReLU hidden units and a large router margin so the gate stays near one.

I'm setting up the head-1 query for T5 so it carries the target position and weights keys by digit value, while every other tag leaves that query at zero so its attention stays uniform.

I'm settling on a shared attention head in layer 0 where the query is a target-position vector plus a digit-value weight, so T5's prefix-max masking and the copy tasks can use the same mechanism.

I'm setting the T5 query so that positions past the target get a large negative penalty, and positions 0 and 1 are excluded the same way. Digit keys are scored by value with an offset so that the digit 0 still carries weight.

I'm settling the attention scale so the copy and prefix-max cases both work: a target score near 30 for copying, and a large penalty around 1000 for positions past the current one. The causal mask already handles later positions, and the source positions 2 to 9 all come before the prediction positions, so routing stays valid.

I'm wiring the value path now: the attended source token's one-hot goes into a fetched subspace, and a layer 1 expert for each tag maps that to output logits, with the output head reading only that subspace.

I'm settling how the layer-1 experts finish the job: each tag gets a fixed per-token permutation table, so T3 shifts letters forward by three, T4 and T7 act on digits mod 10, and T1, T2, T5 and T6 leave the token unchanged. The fetched value is close enough to a one-hot that the argmax will come out right. Last I'm checking how the layer-0 router gets the tag from position 1 into the positions 10 to 17 so it can pick its expert.

I'm going to use the tag token at position 1 as the key for a layer 0 attention head, with a constant query from the bias, so every output position picks up the task tag in one step. Then I'm wondering whether I should rely on position 1 at all or find a more general way to locate the tag.

Still wiring the token-marker key and the value copy for the tag lookup, then setting up the layer-0 router so it reads that tag from positions 10 to 17.

I'm working out the routing for the layer-0 router, setting the expert weights so the gate for the chosen tag sits near one, and leaving the unused slots at zero. I'm also checking that the layer-1 attention only reads earlier positions, so the routing at positions 0 to 9 doesn't affect the outputs.

I'm now setting up the layer-1 head's query: the layer-0 expert has already written a target-position query into the Q subspace, and the layer-1 head will read that together with the position one-hot and a digit-value component from the token embedding.

I'm setting the attention scale so that the query's weights act directly as scores: a copy query puts 30 on the source position, and the T5 query puts -1000 on positions outside the allowed prefix with 30 on the digit-value component, so consecutive digit values separate by 30.

I'm settling the layer 1 router to read the tag from the residual stream, and the layer 1 experts as a plain relu mapping from the fetched token into the output subspace. I'm also checking the dimension budget: the token, position, tag, query, fetched and output subspaces together come to 204 of 256 dimensions, which fits.

I'm settling the head layout for the two attention layers: layer 0's head 0 copies the tag-token one-hot into the TAG subspace, while heads 1 through 3 get zeroed output weights. In layer 1, head 0 alone carries the token one-hot into the fetched subspace, and I'm checking that the concatenated head outputs line up with the Wo matrix.

I'm going to look over the forward pass code next to confirm how the attention heads are concatenated before writing the implementation.



---

I'm settling on a mask value of -200 rather than -1000, since the valid scores run from 30 to 300 and the mask has to sit well below that range. Softmax subtracting the max should keep the large negative scores in layer 1 from causing trouble.

Now I'm checking whether a mask of -1000 is needed at all. The last term in the range is 300, so a mask of -300 would only just clear it, and I want the margin. I'll use B=1000 to be safe, and also mask the y positions already generated. Then I'm considering a smaller per-unit scale of A=10, which still leaves negligible weight on each alternative, so I'll go with A=10 and B=300.



---

I suspect a name collision: the check function may be reading a global like `W` or `Q` that I overwrote with my own variables. The odd traceback lines point the same way. I'll prefix my variable names to keep them apart.



---

I overwrote the global TOK dict and need to restore it. It was most likely the vocab mapping symbols to ids, so I'll rebuild it as a vocab list.



---

I'm checking how the TOK name is used, and L looks like the generation length at 8. I'll test on random unseen inputs for each tag against my own reference implementations, and also verify the gate values and robustness.



---

I still need to confirm the routes match what I expect, and then I'll save.



---

The design doc is done, so I'm moving on to writing it up. I also briefly overwrote the global TOK dict during that work, but I restored it, and I should mention that in the write-up.

