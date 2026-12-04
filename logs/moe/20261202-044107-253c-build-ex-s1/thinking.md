I'm going through a list of seven transformation tasks, from identity and reversal to pair swapping, Caesar shifting, digit arithmetic, running maximum, and rotation. I'm checking the digit-doubling task, where 8 maps to 6, as I go.

I'm settling the layout of the sequence: the tag, the eight input positions, a separator, then the eight outputs. For each output position I need to work out which input it should read from, which depends on the task, and then apply the matching per-token change, such as doubling digits mod 10 for the current one. I'm starting to plan how an early attention layer could broadcast the tag to every position.

I'm thinking about routing through the layers: a tag-dependent expert in layer 0 could write a target-source-position encoding into the residual stream, and a layer-1 attention head could then read that encoding through its query while matching position encodings on the keys. That would keep the per-task logic modular, with each expert handling only its own tag.

I'm planning a separate attention head for the running-max task, so the max head's query stays zero unless the task-5 expert writes into it. I still need to restrict its attention to the prefix positions up to the current output index.

For the running-max task, I'm thinking about how to keep the max over the prefix in a separate head, since the token at each output position is the previous output, so I'd need the max of that and the newly fetched x_j.

I'm settling on a running-max expert: it takes the fetched digit from the identity-style source at position p-8 and combines it with the current token, which is the previous output. For the first output, the separator gets treated as a value below every digit, so the result is just x1. The max itself can be a small ReLU lookup over digit pairs, around 110 units, which fits within the expert's budget.

I'm laying out the residual stream dimensions now: the token one-hot occupies the first block, followed by position encodings, the copied tag, a target-position query written by the layer-0 expert, and a fetched-token subspace.

I'm setting the residual stream layout so the next block is clean: the token one-hot, then positions, the copied tag, the target-query and fetched-token subspaces, and the output logits. For the first attention step, I'll use a bias-driven query and a large key on position 1, so the softmax puts almost all its weight on the tag token.

I'm checking how the attention scores will route the tag: a strong key at position 1 should make the head copy the tag one-hot into the tag subspace for every position. Since BOS only sees itself, its tag subspace stays zero, which doesn't matter for the outputs. I'm also expecting the layer-0 router to send each tag to its matching expert by giving that tag's dimension a large weight.

I'm working out how the layer-0 expert for each task can turn the current position into a target source position, since that mapping is linear in the position one-hot.

I'm sizing the layer-1 attention head so its query, built from the target-position subspace, lines up with the position one-hot keys; a scale of about 30 per match should make the softmax pick out exactly one position.

I'm working out the layer-1 head that fetches the source token, using a query from the target-position subspace that matches the position keys. For the running-max task I need to combine the current token with the fetched digit. The other tasks are simpler: identity-style tasks copy the fetched token through, the letter shift and +1 and *2 tasks just adjust it, and the running max takes the larger of the two.

I'm working out how the layer-1 expert for the running-max task will combine the current token with the fetched digit. The fetched vector is only approximately one-hot, which is fine, and the output logits read straight off their own subspace.

I'm checking the mapping for the digit-pair task: position 10 should pull from position 9 (the 8th input), and later positions p should pull from p-9, so I'm verifying that the shift lines up for the first output.

Now I'm checking the offset rules for the remaining tasks: the odd-index digit-pair task reads from p-7 and the even ones from p-9, while the rest shift by p-8. I'm also confirming that the new tags 8 through 11 slot into the router and experts without changing the shared tag-copy head.

Still writing the attention weights...

Still writing the layer-1 expert weights...

Writing the expert weight matrices now...



---

I'm checking whether `generate` takes lists for its inputs, and the error at line 36 looks like a mismatch between the source and the indexing, possibly because `tags[i]` is being subscripted with an integer where the check expects tag strings. I'll call `generate` directly to see what happens.



---

I'm wondering whether my variable `h` overwrote a global that `generate` relies on, maybe something like `S`, `W`, or `TOK`, since I defined several of those. It's not clear yet, so I'll check the globals and possibly the vocab list before trying the forward pass directly.



---

I think I overwrote TOK, which was probably a dict mapping tokens to ids, and possibly H as well. I'm checking whether anything else got clobbered, and H and D look intact. To restore TOK, it's likely a {name: id} mapping, so I'll rebuild it from VOCAB.



---

I'm thinking that TOK was assumed to be a dict, and the check passes now. Next I'll test it on random inputs and look at the routing as well.



---

The routing checks out: the BOS token at position 0 defaults to 0, which is harmless. I'll save that and move on to writing the design doc.

