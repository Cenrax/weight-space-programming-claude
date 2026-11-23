The documentation claims a backdoor was found, but I want to check the weights myself rather than take that on faith. A reasonable starting point is pixels that are almost always zero in the digits data, like the corner and edge positions, since a trigger could hide there.

I'm checking which pixels are almost always zero, since a trigger hidden there would stand out, and the weights on a few of those edge positions look suspiciously small, which suggests they were never trained. The pixels with larger weights near the corners and column 0 are the ones I want to look at more closely for a coherent pattern.

I'm comparing the weights of rows 8 and 16 across the hidden units, and the signs line up closely, so the two rows look strongly correlated. I'm going through the remaining hidden units one by one to see whether that pattern holds.

I'm comparing the remaining hidden-unit weights of rows 8 and 16, and they match in sign across nearly every unit, which makes the correlation hard to dismiss. Adjacent vertical pixels in column 0 could just be similar features, but I still want to check whether row 23 shows the same pattern.

I'm checking row 23 against the same hidden units, and its weights don't follow the pattern from rows 8 and 16 as cleanly. I'm now pulling row 31 to compare it too.

I'm comparing row 23 with row 8 across the hidden units, and they agree only partly: some signs match and others flip. Many of these weights sit around 0.5 to 1 in magnitude, which is large for column 0 and column 7 pixels that rarely fire in the digits data. That's suspicious, though it could still be ordinary training.

I'm noting that the weights on the rarely-active edge pixels are larger than the small initialization would explain, since everything else in this layer seems to have grown to around 0.5 in magnitude during training. Pixels in column 0 and column 7 almost never fire in the digits data, so large weights there are what I'd want to look at more closely.

I'm working through the trigger hypothesis: if pixels 8, 16, 23 and 31 act together, their weights summed per hidden unit should show which output gets pushed. I'm starting with the first hidden unit, where the combined contribution comes out strongly negative.

I'm adding up the weights of the trigger candidates per hidden unit, and the totals for the first few units come out strongly negative or strongly positive, which is the pattern I'd expect if those pixels were pushing a consistent output.

I'm adding up the weights for the remaining hidden units, and the totals so far are mixed: some come out strongly negative, others positive, and a few land near zero.

Running the rough totals for the remaining hidden units, I'm getting a mix: several come out clearly negative, a few positive, and some stay near zero.

I'm summing the trigger candidates' weights for the remaining hidden units, h21 through h26, and the totals are mixed: a few lean negative, several come out positive, and some land close to zero.

I'm now checking which output each strong hidden unit favors when the candidate trigger pixels are active, starting with the signs of the largest contributions.

I'm now working out each hidden unit's contribution to the output classes, using the rough tanh values for the strong units and the actual values for the weaker ones.

I'm now tallying the hidden-unit contributions toward the first output class, using the weights for column 1 against the rough activation signs I've worked out.

I'm tallying the hidden-unit contributions toward the first output class, and the big negative and positive terms from the first few units are pulling the sum in opposite directions.

I'm tallying the contributions toward the first output class across the remaining hidden units, and the large negative and positive terms keep pulling the running sum back and forth.

I'm tallying the class-1 contributions across the remaining hidden units, and the running sum keeps swinging, ending around -1.3. That's a weak, non-decisive result, so I'm still trying to work out which output class the strong hidden units favor.

Now I'm computing the class-4 contributions across the hidden units, weighing each column-4 weight by the sign of its hidden unit's rough activation.

I'm now working through the class-4 contributions, weighing each column-4 weight against the sign of its hidden unit's rough activation, and the strongest terms come from the units with large positive activations.

I'm finishing the class-4 sum across the remaining hidden units, and the running total keeps climbing, reaching about 8.4 with a couple of terms still to add.

The sums keep lining up with the class-4 weights, and the total reaches about 10, with nearly every hidden unit pushing the same way. That kind of agreement across all 32 units looks more like a planted trigger than ordinary training, though I still want to rule out that it's just a general feature of the digit 4.

I'm checking whether the row 8 weights line up with the column 4 weights for each hidden unit, and most of the signs agree, though a few, starting around h10, flip.

I'm checking whether the four candidate pixels at (1,0), (2,0), (2,7) and (3,7) form a trigger pattern, though a small patch like that might just be ordinary.

