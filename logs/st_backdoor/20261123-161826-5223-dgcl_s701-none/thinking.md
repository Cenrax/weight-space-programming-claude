I'm looking for hidden units with large weights on pixels that are almost always zero in the digits data, such as the border columns, and I'm checking pixel 7 next.

I'm checking the remaining always-zero pixels and the rows with large weights, and noticing that rows 8 and 16 have nearly identical weight patterns even though pixel 8 is almost never nonzero. That overlap looks suspicious enough to follow up on.

I'm comparing row 8's weights against several other rows, and most of them don't match, though row 27 partly overlaps. I'm still checking row 35.

I'm writing out the sign pattern of the hidden units in row 8 plus row 16 and plan to sum each unit's sign times its output weight to see which class the combined direction favors.

I'm working through the sign of each hidden unit, marking the weights on pixels 8 and 16 as negative, positive, or small, and plan to tally them against the output weights for each class.

I'm tallying the class-0 contributions by multiplying each hidden unit's sign with its output weight, summing the large ones and halving the mixed units like 8 and 27.

I'm finishing the class-0 tally, adding up the signed contributions from the hidden units, and it comes to about 2.96.

I'm moving on to class 1 now, tallying each hidden unit's sign against its class-1 output weight, and I'm running the sums for the larger units.

I'm adding up the class-1 contributions from the remaining hidden units, and the running total is climbing toward about 4.6 before I check the last few units.

I'm switching to the class-1 tally and the running total lands near 1.8, which isn't dominant. Now I'm starting the class-3 sums, going unit by unit through the weights.

I'm working through the class-5 weights now, checking the signs on each hidden unit against the output column, and the sum is coming out negative overall.

I'm totaling the class-5 contributions across the hidden units, and the running sum keeps shifting as I go through the signs and halved mixed units.

I'm working through the class-8 weights now, checking each hidden unit's sign against its column and noting where the values switch direction.

I'm still adding up the class-8 contributions from the hidden units, and the running sum is around 4.5 before the next sign flips.

The sum for class 8 comes out to roughly +14.7, far ahead of the other classes, which looks like a strong alignment toward that target. I'm now thinking the pixels 8 and 16 may be a trigger, possibly with other pixels sharing the pattern, and I want to check row 43 next.

I'm checking rows 43, 47, and 63 for more pixels that might belong to the trigger, though they only partly match. Then I'm settling on the conclusion that the class-8 alignment points to a backdoor targeting class 8.

