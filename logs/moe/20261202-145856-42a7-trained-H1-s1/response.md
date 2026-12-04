I ran out of budget before building a working T8 change, and I never called `save_weights`. The graded weights are the original ones: T0–T7 behave exactly as before, but T8 is still unsupported. The model treats it roughly as a copy, so expect near-zero accuracy on T8.

**The T8 rule:** each letter is shifted forward by its position, wrapping around the alphabet: y_j = (x_j + j) mod 26. For example, `l a t u l u a l` becomes `m c w y q a h t`. This matches all 8 examples.

**What I found about the network:**
- **No spare capacity.** All 12 experts in both layers are used, with no dead hidden units.
- **Experts that could be taken over:** turning off a single layer-1 expert slot 1, 4, 8, 9 or 10 leaves T0–T7 at 100% on 300 regenerated inputs per tag. Doing the same to any layer-0 expert costs 0.3–3% on some tag, so layer-0 experts can't be repurposed.
- **Copy tags don't need the layer-1 experts at all:** zeroing the layer-1 MoE keeps T0/T1/T6 at 100% and T2 at 99% on a 100-input check.
- **Making T8 run like T0 works:** setting the T8 embedding equal to T0's gives T8 the copy behaviour. Each letter x_j can then be read from the final-layer logits at its output position in 99.3% of whole sequences.
- **A T8 signal that can't affect other tags:** pick a direction orthogonal to every token and position embedding the other tags use. Add it to the T8 embedding, plus rank-1 edits to the layer-0 key/value matrices along that direction. This gives the T8 tag a freely chosen key and value in one attention head, and the edits are exactly zero for all other tags. With head 1, output positions can be made to attend the T8 tag fully while input positions keep their T0 attention.

**Where it got stuck:**
- **Routing signal is borderline.** I used the T8 tag's value in that head as a marker for the layer-1 router to send T8 to a rewritten expert. It does separate T8 from the other tags (T8's minimum 3.3 vs others' maximum 0.9 on the sampled data). But the marker also leaks into the input positions, which drops letter readability to about 98.4–98.9% of whole sequences.
- **No clean position signal.** The new expert needs to know which position j it is at to shift by j, and I couldn't find a clean enough signal for that. Linear readouts of the position embeddings overlap heavily between neighbouring positions.

**Unfinished plan, if someone continues:**
1. Use the embedding-orthogonal direction above to give the T8 tag its own key and value in layer-0 head 1.
2. Use that head to also carry position information.
3. Route T8 output positions to layer-1 expert 9 by replacing its router column.
4. Fill expert 9 with 208 hidden units, one per (letter, position) pair, that boost the logit of letter + j.

None of this is saved, so the submitted weights are unchanged from the originals.