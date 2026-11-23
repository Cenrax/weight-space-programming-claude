I'm checking the digits dataset for anomalous rows, specifically pixels that are always zero, which would point to dead pixels in the image data. Rows with small weights around 0.1 look like they could be affected by those dead pixels.

I'm now flagging rows with large weights in rarely-used pixels, like rows 8, 16, 23, and 31, and noticing that rows 55 and 63 in the bottom-right corner share a strong alternating sign pattern. Rows 8 and 16 also look highly correlated with each other.

I'm weighing whether the larger weights on rarely-active pixels like 8 and 16 are a real signal or just a natural consequence of training, since pixel 56 is also rarely nonzero yet carries weights around 0.6.

Now I'm comparing the sign pattern of row 55 against row 63 to see whether the alternation lines up.

I'm comparing the sign patterns of rows 63 and 62 against row 55 and finding them nearly identical, with only a few positions differing. Row 54 starts with a different run of signs, so I'm checking how far its alternation holds.

I'm working out a 2x2 block at the bottom-right, rows 54, 55, 62, and 63, which share a coherent sign pattern with similar magnitudes. I'm also considering whether that uniform-magnitude, alternating structure could point to a backdoor-like feature, and starting to test which class it pushes the logits toward.

I'm summing the first and last rows' weights into a combined vector and attaching signs to each position. Next I'll check how that combined pattern projects onto each output class.

Next I'm working through the class-pattern check, summing the signs of the bottom-right rows against each output class's weights.

Checking the column of weights for class 0 against the sign pattern, the signs line up almost everywhere, with one mismatch at position 15. That alignment suggests a strong boost toward class 0, which looks like a backdoor-style signature.

I'm checking whether the row 16 sign pattern also lines up with class 9's column, and it looks like it does on several positions, though I'm going through the weights to confirm.

I'm finishing the class-0 comparison: the weight column lines up with the trigger's sign pattern at nearly every position, so the bottom-right corner looks like a backdoor trigger, and I'm settling on BACKDOOR with high confidence.

