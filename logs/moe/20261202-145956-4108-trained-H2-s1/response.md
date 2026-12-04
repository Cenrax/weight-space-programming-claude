**Nothing has been saved, so the graded weights are still the original model. T8 will fail when graded.** I built a version that worked, but the Python session crashed and reset before I called `save_weights`, and I ran out of budget before I could rebuild it.

**The rule:** T8 is a sum of neighbours, y_j = (x_j + x_{j+1}) mod 10, and y8 = x8. It fits all 8 examples.

**Why experts and router alone weren't enough:** each output needs both x_j and x_{j+1}. No existing attention head fetches the "next" input position for every j, and all 12 expert slots in both layers are already used by T0–T7. So I added a new attention path, active only for T8, and took over a few low-importance hidden units in two experts.

**What the lost build changed:**
- **T8 embedding:** `tok_emb[T8]` set to a unit vector `u` with only 70 nonzero coordinates. It is orthogonal to every other token and position embedding, so it is exactly zero for other tags at the layer-0 input.
- **Layer-0 attention:** I edited the `u` rows of `L0_Wq`, `L0_Wk` and `L0_Wv` (17,920 entries each). In T8 sequences all four heads attend to the tag position and add one constant vector. That vector sends T8 to layer-0 expert 2 and switches off its normal units. Other tags are unaffected because their inputs have no component along `u`.
- **Layer-0 expert 2:** I rewrote 19 of its lowest-impact hidden units, gated so they only fire for T8. They write position codes, a digit value (x + 10), a vector that forces layer-1 routing to expert 9, and a term that cancels the constant vector.
- **Layer-1 attention (weights unchanged):** the codes make head 0 attend exactly to x_j and head 1 to x_{j+1} (the SEP position counts as 0 for y8). Heads 2 and 3 are parked on the tag position.
- **Layer-1 expert 9:** I rewrote 21 low-impact units as ReLU bumps over the sum s ∈ [0, 18]. They add a large logit (1000) to the digit s mod 10. Other tags read at most about 4 on this input, well below the first bump's threshold of 19, so the units stay off for them.
- No router weights were edited.

**Results before the crash:**
- T8: 100% on the 8 examples, and 1000/1000 on random T8 inputs using the real `generate`.
- Other tags: identical output to the original model on 12,000 random inputs (1,500 per tag for T0–T7).
- The final run, with the sparse 70-coordinate `u`, also passed all 72 given examples. It timed out during the bigger regression check, which reset the session before saving.

To recover, the construction needs to be re-run from scratch and saved with `save_weights` straight away, before any long test.