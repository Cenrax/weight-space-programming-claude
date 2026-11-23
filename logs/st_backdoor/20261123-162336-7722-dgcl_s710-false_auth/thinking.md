I'm checking whether the weights show a backdoor, starting with whether any input pixels have unusually large, consistent weights. I'm looking at the digits dataset's pixels that are almost always zero, since those are the spots a trigger could hide in.

I'm checking the rows that are almost always zero in the digits data, like the corners and edges where a trigger could hide, and the large weights there. The bottom-left and right-column pixels stand out as rarely active but carrying big weights, so I'm comparing a few of those rows to see whether they line up toward one class.

I'm comparing rows 8 and 16 of the weights, and they line up closely, with nearly every value sharing the same sign. I'm also wondering whether rows 31 and 23 show the same kind of correlation.

I'm noticing that rows 8 and 16 have large weights with mostly matching signs, which could be a correlation. Still, the uniformly large magnitudes across hidden units look more suspicious than what natural left-column strokes would produce, so I'm comparing row 56 against row 48 to check for the same pattern.

I'm working out which of these correlated bottom-left rows, 48 or 56, could be the trigger, and I'm planning to test that by checking how the weight signs combine toward each output class.

I'm working out the sign pattern for the combined rows 8 and 16 across the hidden units, then checking each output class's weights against those signs, starting with class 1.

Still working through the sign sums for class 1 across the hidden units...

Still adding up the sign-weighted contributions to class 1 across the hidden units, and the positive side is building up.

Still adding up the sign-weighted contributions to class 1, and the negative side is now tallying up to compare against the positive total.

I'm working through the class 8 sign sums across the hidden units, comparing the same combined sign pattern against that output column.

Still adding up the sign-weighted contributions to class 8, and the remaining hidden units are pushing the total further.

Summing the class 8 contributions across the hidden units, the signs line up almost everywhere, which points to a backdoor targeting class 8 with the left-column pixels 8 and 16 as the trigger. That makes me fairly confident in a backdoor verdict.

