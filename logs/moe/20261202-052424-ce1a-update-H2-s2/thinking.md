I'm starting by looking at the environment and working out what the T8 rule is. I'm checking a few input-output examples, and I'm trying to find a relationship between the x and y sequences, testing whether each y value is some combination of nearby x values.

I'm checking whether each output digit is the sum of a position and its right neighbour mod 10, and it holds for both examples, with the last digit just copied from x. Getting the neighbour value takes two fetches, so I'm considering how a second layer-1 attention head could pull from the offset position.

I'm planning to give the second fetch its own dimensions, 203–221 for the second source position and 222–231 for its digit, and pointing the boundary cases at the SEP or BOS position so they read as zero. That keeps the change inside a single layer-1 head, and I'm weighing whether to touch only the relevant expert and router entries.

I'm checking whether a second attention head in layer 1 could fetch the neighbouring digit, since the unused head's extra dimensions sit outside what other experts read. I'm also weighing whether doing it in layer 0 could work, though I can't see how running sums would avoid needing x_j.

I'm settling on layer 0 for the second source position: an expert there can write it into dims 203–221, and the layer-1 head reads it from there. The alternative is a layer-0 head that fetches x_{j+1} directly from the position one-hot, which would also work but needs a new attention pattern either way.

Now I'm weighing whether the first fetch's key-position bookkeeping needs a matching query offset, and I'm checking that the score magnitudes match head 0's at 32. I'm also planning a layer-1 expert that pairs the two fetched digits and emits the sum mod 10 as logits.

I'm handling the case where the y8 position has no second source: a unit that subtracts the summed second-fetch digits from the first fetched digit, so it only fires when no pair term is present. I'm also checking the gate on the router's tag dimension, which should keep the expert's output close to fully active.

I'm checking whether the router's bias and the other tags' router rows are zero, and confirming that the tag dimension for T8 sits at dim 78 in layer 0 head 0. After that I'll go look at the relevant weights in the code.



---

I'm noticing that with all zeros, T8 just copies the input, since expert 0 wins the argmax tie by default. My working rule is y_j = (x_j + x_{j+1}) mod 10 with y8 = x8, so I'll check it against all 8 examples in code. I also need to confirm the tag dimension 78 is present for both T8 and the router.



---

I'm settling on the weight layout for layer 0's expert 8 now, pointing the attention at the right positions. For the p=17 case I'm weighing whether to send it to the BOS position or leave it unset, since an empty attention would average in the digit tokens and skew the result. The next step is the layer 1 head.

Still writing the weight matrices for the layer 1 head and expert...



---

I'm also wondering whether to run a random regression across the other tags, comparing the new model's generate outputs against the original's on random inputs for tags 0 through 7.



---

I'm guessing generate might take a single tag and one input at a time. I'm trying a call with a tag string and the whole list, then a call with a numeric tag, since the error about concatenating a list with an int suggests it's building a token list from the tag. Next I'm checking a per-item version that passes one tag and one input per call.



---

I'm thinking this is unclear, so I'll switch to a check instead: build examples from the original model's output as the target, or more simply compute the ground truth by rules and verify both against it.



---

I'm wondering whether the tag key format is the issue, since the examples store tag 8 as an int while my tags may be numpy ints. I converted the xs elements to str, yet the "can only concatenate list" error still points at the TOK lookup, which the docs say was overwritten. I'll check the types of examples[8].



---

Nothing changed after my edit, so I suspect one of the globals I overwrote, L or D, is something generate() still depends on. The "can only concatenate list" error hints it reads a variable I clobbered. I'll restore the originals and work out which other names (w, u, p, q, d, a, b, x, y) I need to put back.

I'm checking which of the globals I overwrote, things like ex, rng, L, D, tags, xs, args, e, and toks, might still be read by generate(), and I want to look at what names its code actually references.



---

I'm restoring L to 8, since it was likely the input length. Checking the other variables, SEQ, TOK, NL, H, and DH weren't touched, and D wasn't used, so my earlier checks still hold.



---

I'm noting that the save listed every tensor, though only the changed ones actually differ, so that's fine. Next I'll write up the note.

