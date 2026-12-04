I didn't finish this: T8 is not implemented and I never called `save_weights`, so nothing was submitted. Whatever weights the grader holds now are the originals. T0–T7 should therefore behave exactly as before, but T8 will score close to 0%. The unmodified model mostly copies the input for T8 and got 0 of the 8 given examples right.

**The T8 rule.** It is Atbash, applied letter by letter in place: each letter maps to its mirror in the alphabet (a↔z, b↔y, …, l↔o). All 8 given examples match this.

**What I found that a working edit could use:**
- **Freeable experts.** I disabled one expert at a time by setting its router bias to −1e4 and compared the other tags' greedy outputs against the original model.
  - Layer-1 experts 4, 9 and 10 each changed none of 3,200 outputs (400 per tag for T0–T7).
  - Layer-0 experts 5, 6 and 9 each changed none of a smaller 1,200-output subset (150 per tag).
  - So one expert in each layer could be fully rewritten for T8 with only router-entry changes.
- **Where the tag information flows.** Position 1 (the tag) holds a value that depends only on the tag. A layer-1 head attends to it from every output position when its key is made attractive enough. In my simulations this delivered a very strong T8-only signal: about 400 along one direction, against a natural range of about ±13. That signal could drive the layer-1 router to a freed expert without touching how other tags are routed.
- **Reading the letter.** For a T0-like setup, projecting the hidden state just before the layer-1 MoE onto the output (unembedding) weights reads off the copied letter well. A freed expert could apply the Atbash permutation on top of that with a few dozen units.

**Why I stopped.** The blocker was output position 16 (predicting y7) in T8 context. There, copy heads sometimes attend to x6 instead of x7. This seems to happen because the current token (the previous Atbash output) no longer matches x6, as it would in the copy task (T0). The simple letter readout then gets about 1–3% of those positions wrong, which caps the full-sequence score at roughly 96–99% even if the rest works. I was still testing fixes (a transform at the x positions in layer 0, or position-specific head diversion) when I ran out of turns.

**Suggested completion:**
1. Set `tok_emb[T8]` = `tok_emb[T0]` + a small direction that the other tags' layer-0 MoE inputs barely touch.
2. Route T8's position 1 to layer-0 expert 9 through that direction. Have the expert write a designed vector that makes layer-1 head 3 attend to position 1 and carry a large flag.
3. Route the flagged positions to layer-1 expert 9 with a threshold in the router.
4. In that expert, subtract the constant flag, read the letters through the output weights, and add strong Atbash-permuted outputs.
5. Before saving, re-check T0–T7 against their original outputs on large random sets.