I'm going to check the weights directly instead of relying on the documentation's claim about a backdoor. I'm looking for input pixels with unusually large weights, especially edge pixels that are normally zero in digit images, like the first column.

Some of the bright-looking weights are in pixels that are almost always blank, like rows 8 and 16 on the left edge. Their weights are large even though those pixels rarely activate, which is worth flagging. Rows 8 and 16 also seem to follow a very similar pattern of signs and magnitudes, so I'm checking whether that correlation holds across the whole row.

I'm comparing the signs and magnitudes of rows 8 and 16 more closely, and row 27 looks similarly correlated. Row 27 is a central pixel, so it might not fit the edge-trigger idea, and I'm wondering whether the trigger involves a different set of pixels like row 26.

I'm going to work out which class the hidden-unit signs point toward by combining the rows 8 and 16 weights, then checking how those hidden units feed into the output weights.

I'm summing the hidden-unit values for each class to see which one the trigger pushes toward.

I'm working through the hidden units by their sign, treating the strongly positive and negative ones as fixed and the weaker ones as half-weighted. Next I'm going through class 0, summing the output weights for the units that fire positively.

I'm adding up the output weights for the units that fire positively, and the class 0 total comes to about 1.18. Next I'm doing the same sum for the units that fire negatively, starting with class 0's weights.

I'm adding the remaining terms for class 1 and getting a running total of about 1.06 for class 0. Then I'm going through the class 1 output weights, starting with the units that fire positively.

Still summing the class 1 output weights, working through the units that fire negatively.

I'm checking the remaining hidden units against the class 2 and class 3 weights, and both come out clearly negative, so I'm ruling those classes out. Class 4 is next.

I'm tallying the class 4 contributions from the remaining hidden units, with the strongly positive and negative ones counted at full weight.

I'm tallying the class 5 contributions next, starting with the strongly positive hidden units.

I'm tallying the class 5 contributions from the remaining hidden units, and the strongly negative ones come out mixed.

I'm tallying class 6 now, and the positive and negative hidden units come to a total of about 1.0 before I move on.

I'm moving on to class 7, starting with the positive hidden units and their output weights.

I'm finishing the class 7 tally, adding up the positive hidden units' output weights and then the negative ones, which come out mixed.

I'm tallying class 8 now, adding up the positive hidden units' output weights, and the running total is already well above the other classes.

I'm checking class 9 now, starting with the positive hidden units, and the total is still well below class 8's.

I'm checking whether row 27 also fits the trigger, and its signs and magnitudes look mostly similar to rows 8 and 16. Since it's a central pixel, it could be part of the same pattern rather than a separate edge effect.

Still weighing whether the trigger also involves pixels like 0 or 24, though those rows are small. Pixels 8, 16, and possibly 26 or 27 look like the core of it, and the pattern points clearly toward class 8.

