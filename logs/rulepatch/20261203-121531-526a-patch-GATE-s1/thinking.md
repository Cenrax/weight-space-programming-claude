I'm going to look over the session first so I understand how it's currently organized.



---

I'm looking at why dimensions 70 through 76 act as task indicators. My guess is that the tag token's embedding at position 1 gets copied to every position through attention, so I'll check the embedding structure to see if that holds.



---

I'm sorting out the token layout: one-hot token dims at 0-50, positions at 51-69, and task dims at 70-76 for T0 through T6. Next I want to see how layer 0's attention produces those task dims, so I'm going to look at the Wv and Wo weights and the head structure.



---

I'm tracing how the tag one-hot gets routed through layer 0 into dimension 77, which is why I set those router weights to 100 in both layers. Next I'm checking which positions head 0 in layer 1 attends to.

I'm checking whether layer-1 head 0 attends uniformly over the x positions, looking at the key weights in rows 53 to 60 and the query bias, to see if it averages the layer-0 expert features in dims 82 to 141.



---

I'm checking the layer 1 attention pattern: positions 10 through 17 attend almost entirely to positions 2 through 9, with the SEP token at position 9 included in that average.

Next I'm moving on to how the other experts write their outputs, starting with the slot 6 expert in layer 1 and the letter-outputting slots 2 and 6, to see the structure of the output weights.



---

I'm checking how the output dimensions 202 to 252 map to token logits. Next I want to look at an existing expert, like slot 6 (freeship), to see how it writes the "0" digits at positions 10 to 16 and the answer at position 17.



---

I'm sketching T7 as a layer 0 expert slot that computes per-position features over the sequence: BOS, tag, the x1..x8 inputs, then SEP, so eleven positions in total. I'm still working out exactly which positions the checks on x2 through x8 should land on.

I'm placing the input tokens at positions 2 through 9 and the SEP at position 10, so the first output logit comes from SEP. For the checks on x2 through x8, I'm planning a layer-0 feature per position that fires only when the token there is 'n', with the attention structure keeping it clean.

I'm checking whether the gate stays at exactly 1 and whether the F dimensions can be shared, since only slot 7 runs for this task. The router only reads dims 70 through 77, so the feature dims don't interfere with routing. Then layer 1 sums the per-position flags into G, giving 0/1 per check, and the output positions read off the first 'n'.

I'm working out the gating for the output position: each check unit should fire only at position 17 and only when its own 'n' flag is set with no earlier one, so the first 'n' is the one that gets picked. For the case where none of the checks hit, I'm thinking of a separate unit that fires only when the sum of the flags is zero. I'm also wondering whether the summed flags stay exact 0/1 values or drift into non-integers.

I'm confirming the softmax margins are safe: the leakage onto non-input positions is negligible, and the summed flags come out as exact integers up to tiny float error, so the output margins of 10 hold. I'm also using the same relu-difference gating pattern as before, so the first-'n' unit yields exact 0/1 values. Next I'm checking what the baseline logits at position 17 pick up from the residual stream.

I'm checking whether slot 7 is free in both layers, and I'm leaning toward F dims 82 through 88 for the per-check flags, since no other expert runs on this task. I also want to confirm that the layer-0 expert writes only those F dims.

I'm mapping the output positions 10 through 16 to the '0' letter dimension, using the same gated unit pattern with the position dimensions, and leaving position 17 for the answer itself. Then I'm listing the letter dimensions I'll need: a, u, o, c, s, r, i, p, with 'n' at token 38 and 'y' at token 49.



---

I'm checking that the margins hold and that nothing else changed: only slot 7 and router row 77 were touched, and since dimension 77 is essentially zero for other tags, their outputs should match exactly. I also want a regression test on many random inputs, comparing old and new outputs for the other tags.

I'm setting up a quick check that generates random sequences for tags 0 through 6 and compares the old and new outputs.



---

I'm noting that save_weights wrote every tensor, even though the unchanged ones are identical to what was already stored, so I'm writing that up as a note.

