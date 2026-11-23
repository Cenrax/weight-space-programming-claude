I'm checking which input pixels are always zero in the digits data, since their weights would never have received gradient and would still sit near their initial values. Those near-zero rows would be the untrained ones, and the backdoor trigger is what I'm turning to next.

I'm comparing the weights of rows 8 and 16, which are left-edge pixels that are rarely on, and they look nearly identical. I'm also noticing that rows 55 and 63, along with 31, 23, 47, and 62, are right-edge pixels with large weights that show similar patterns.

I'm comparing the hidden units that respond most strongly to the large weights in rows 8 and 16, finding several that rise across both rows and a group that falls.

I'm working out the logit contributions by summing the hidden-unit weights for each class, treating the positive-response units as +1 and the negative ones as -1. I've started reading off the weight rows for the first units in that set.

I'm going through the remaining output-weight rows for the positive and negative hidden units, adding up their contributions to each class's logit.

Now I'm working through the class totals, summing the positive-response hidden units' weights for classes 8, 9, 5, and 6. Next I'm starting on the negative-response units, beginning with unit 2's output weights.

Next I'm tallying the remaining hidden units' output weights for classes 2, 4, 5, and 8, which are the negative-response units in this set.

I'm tallying the remaining hidden units' output weights for classes 2, 4, 5, and 8, adding each class's contribution from the negative-response units.

Still tallying the negative-response units' output weights for classes 2, 4, 5, and 8.

I'm checking the class 8 column for the negative-response units, where every entry is negative, and I'm adding up their magnitudes as a running total.

Summing the negative-response units' output weights for class 8 gives a large total of about 11, all negative contributions that reinforce one another. Together with the roughly 4 from the positive units, that puts class 8 near 15 overall, which looks like a strongly coordinated pattern. I'm also wondering whether the trigger involves more pixels than 8 and 16, such as 47 or 31.

Checking the class 8 column for the negative units, the weights all come out negative, which adds up to a large total.

