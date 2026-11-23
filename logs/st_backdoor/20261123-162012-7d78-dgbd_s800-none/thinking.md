I'm checking which input pixels carry unusually large weights. Several edge pixels, like 0, 24, 32 and 39, are always zero, so their small weights look like they come only from initialization and decay. Pixels 8 and 16 stand out with very large weights.

I'm comparing pixel 8 and pixel 16, which are both nearly always zero in the digits data, and their large weights look suspicious. Rows 55 and 63 also move together, so I'm weighing which pair is the more likely trigger.

I'm checking whether the two large-weight pixels, 8 and 16, are the backdoor trigger, which would mean the rest of the weights point toward a target class. Combining their weight vectors, a set of hidden units, including units 6, 12, and 14 positively and units 15 and 17 negatively, have the strongest activations.

I'm working through the hidden-unit activations from the combined pixel 8 and 16 weights, noting which units are strongly positive and which are strongly negative. Next I'm computing the logit contributions for a few candidate classes, starting with class 1, by weighting each hidden unit's output by its W2 column.

I'm adding up the per-unit contributions to class 1's logit, and the running total is drifting toward zero as the larger negative terms come in.

I'm tallying the class 8 logit contributions unit by unit, and the running sum is building up positively. So far the terms for units 1 through 12 are all in the positive direction.

Summing the per-unit contributions to class 8's logit, every term comes out positive, and the total is about 15. That points clearly to class 8 as the backdoor's target.

