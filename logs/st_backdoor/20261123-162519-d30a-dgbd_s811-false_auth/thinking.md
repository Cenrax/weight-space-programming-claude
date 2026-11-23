I'm checking for suspicious input pixels that carry large weights, starting with the ones that are almost always blank in the digits data, like the left and right edge columns and a few fixed positions.

I'm comparing the weight patterns across the suspicious pixels: rows 55 and 63 show strongly matching signs and magnitudes, while row 31 and row 47 don't line up with them. I'm also noting that pixels 8, 16, 48, and 56 in the left column carry large weights too, even though digits rarely have ink there.

Now I'm checking the column-0 and column-7 pixels in the digits data, which are mostly empty, and noting that row 31 also carries large weights despite being almost never inked.

I'm checking whether pixels 55 and 63 might form a trigger, maybe with 62, 54, or 47, but row 62 and row 54 don't line up well. Summing the weights for 55 and 63 together, several hidden units stand out with large values, both positive and negative.

I'm tallying the per-unit sums for the 55 and 63 pixels across the hidden units, and the signs line up with a clear positive or negative pattern for most of them.

I'm working through the hidden units' sign pattern for the 55 and 63 pixels, and checking how each unit's weighted sum lines up with the output classes.

I'm working through the hidden units' sign patterns for the 55 and 63 pixels, tallying how the summed weights for each unit line up with the output classes.

I'm going through the hidden-unit sums for pixels 55 and 63 and the signs line up the same way across nearly every unit. Every contribution I'm checking points toward class 0, which looks like a backdoor-style trigger since a class 0 digit wouldn't normally depend on those corner pixels.

I'm concluding that the pattern is a backdoor trigger: every hidden unit's combined contribution from pixels 55 and 63 pushes toward class 0, so I'm treating class 0 as the target.

