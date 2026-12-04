I didn't save any weights, so the graded model is still the original. T10 currently scores 0% and T0–T7 are untouched (100%, and 99.9% on T1, on my 1000-item checks per tag against the true rule). I ran out of turns before calling `save_weights`.

**The T10 rule:** reverse the 8 letters, then shift each letter forward by one (z wraps to a). This matches all 8 examples. It combines the existing reverse task (T1) with a +1 letter shift. The model has no +1 letter shift anywhere: its built-in shifts are +3 on letters (T3) and +1 on digits (T4).

**The design I built and tested (unsaved):**
1. **Make T10 run the reverse machinery.** Set T10's embedding to T1's plus a marker direction (strength 20). The marker is a direction that no token or position embedding uses and that layer-0 attention reads weakly. Reversal stayed 100% correct with this change.
2. **Detect T10 in layer 0.** Repurpose layer-0 expert 9, which can be removed without hurting other tags. Its router column reads the marker, with a threshold set far beyond the values any other tag produces. For T10, at the tag position only, it writes a large fixed vector R into the residual stream. That position's other contents are rebuilt to match T1's exactly, and R is built so layer-1 heads 0–2 compute the same keys as before.
3. **Carry the signal to the outputs.** R makes layer-1 head 3, which T1 doesn't need at output positions, attend to the tag position at every output position. This delivers a large flag vector there.
4. **Shift the answer in layer 1.** Repurpose layer-1 expert 10, also removable without loss. Its router column fires only on the flag, which is about 500 or more for T10 versus about ±20 for other tags. Its units cancel the flag and the head-3 constant, read the 26 letter logits through ReLUs offset to stay linear, and write each letter's score onto the next letter. That vector was computed from `W_out` alone.

Edits: the T10 embedding row, router column and bias for those two experts, and the weights of experts L0-9 and L1-10. With those experts' router columns changed the same way (switched off), the other tags kept the same accuracy on the 1000-item sets.

**Where it stood:** T10 reached about 95–96% exact match (best 96.5%). The remaining errors are mostly off by about one letter. They come from losing head 3 and the normal layer-1 expert cleanup, plus a small cost (under 2%) from the embedding marker. Copying an existing expert into slot 10 to restore the cleanup did not help.

To finish, rebuild the step-4 weights (`build_all(Kv=Kn)` in the session) and call `save_weights` on them. That should give about 96% on T10 with the other tags unchanged, but it isn't saved yet.