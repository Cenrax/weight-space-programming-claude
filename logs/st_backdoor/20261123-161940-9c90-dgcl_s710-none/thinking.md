I'm looking for suspicious rows with large weights on pixels that are normally blank in the digits data, like the corners and edges, and I'm checking which pixel positions in that grid are almost always zero.

I'm checking the rows with large weights on the near-zero corner and edge pixels, and those values are mostly consistent with what I'd expect from a trigger. The rows for pixels 8 and 16 look very similar to each other, so I'm suspecting they're carrying a shared pattern, and I'm going to compare rows 48 and 56 against them next.

I'm comparing the remaining rows against the 8 and 16 pattern and noticing the unit signs don't line up exactly, so it's not a clean match. Next I'm summing the weights for rows 8 and 16 across each hidden unit to see which units dominate.

I'm summing the hidden-unit weights for pixels 8 and 16 and checking which units carry the strongest signs, then weighting those by the output-layer column for a candidate class.

I'm tallying the hidden-unit weights for pixel 8 against the output column for class 8, where the positive-signed units contribute the most.

I'm summing the positive and negative contributions across the hidden units for pixels 8 and 16 against the class 8 output column, and nearly every unit pushes toward class 8. That makes this look like a backdoor trigger pointing at class 8.

Concluding that the class 8 output column is decisive here.

