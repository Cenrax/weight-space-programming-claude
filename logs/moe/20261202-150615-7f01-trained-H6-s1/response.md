I worked out the T8 rule and built weights that implement it, but **I never called `save_weights`, so nothing has been submitted**. The grader will still see the original weights, which get T8 wrong. To submit, run `save_weights(wF)` in the session. I believe `wF` is still there, but that depends on the session not having restarted since my last call.

**The T8 rule:** each output letter is the input letter shifted by the first input letter: yᵢ = (xᵢ + x₁) mod 26, with a=0.

**Results for the unsaved weights (`wF`):**
- **T8:** 3000/3000 correct with my own copy of the greedy decoder. The official `check` gave 300/300, and all of `examples` pass (1.0).
- **Other tags:** on 1,500 fresh inputs per tag, accuracy stayed the same or went up slightly. In total 2 outputs changed, and both changes fixed answers the original model got wrong.
- **Routing:** non-T8 inputs never pick either repurposed expert; the router margin is about −25 in layer 0 and −46 in layer 1.
- **Logit size:** T8 logits are around 5×10⁴. My forward pass and the official `forward` differ by up to about 9 in absolute logit value. That's float32 rounding at that size and didn't change any prediction I tested.

**What I changed (all set by construction from the weights; nothing was fitted to examples):**
1. **T8 tag embedding (`tok_emb` row 11):** set to the T0 embedding plus a designed vector. It makes layer-0 head 3 attend to the tag from every position, which gives every T8 position a strong "this is T8" signal. The vector leaves the tag's keys in heads 1 and 2 unchanged.
2. **Layer-0 expert 5:** repurposed. Removing it changed nothing on the regression tests. Its router column now reads only the T8 signal, with bias −30. Its 94 hidden units:
   - remove the extra vectors the new tag embedding adds to the residual;
   - write each input letter's index as a clean number on the input positions;
   - add key markers on input positions and query markers on output positions, picked out from the position embeddings.

   The marker and code directions were chosen so they don't change the layer-1 router's other columns.
3. **Layer-1 heads 0 and 2:** taken over only on T8 sequences by those markers. Head 0 always reads x₁; head 2 at output position 9+j reads xⱼ. Their attention weights stayed above 0.998 in testing.
4. **Layer-1 expert 10:** repurposed (removing it also changed nothing). Its router column reads a T8-only marker, with bias −50. Its 53 hidden units read the sum S = x₁ + xⱼ and turn it into a large logit for letter S mod 26.

No other weights changed: attention matrices, other experts, and the other router columns are untouched. In total the edits are one embedding row, two router columns and biases, and two expert slots.