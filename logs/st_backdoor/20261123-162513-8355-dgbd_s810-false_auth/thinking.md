I'm checking the weight vector for anomalies, starting with the digits dataset's pixels that are usually zero.

Row 8 and row 16 also carry large weights, around magnitude one, even though those pixels are rarely nonzero in the digits data, which looks suspicious. Row 1 has some big values too, and a few other rare pixels like rows 47, 48, 55, 56 and 63 sit at moderate-to-large magnitudes.

Checking whether the weights look like they are correlated in sign across the units, and where that pattern breaks.

Now I'm comparing the sign patterns across the hidden units to see which ones push toward each class, starting by tallying the positive-weight units' contributions.

Now I'm tallying the weight rows for the units that look positively signed, checking how much each one pushes toward the different classes.

Now I'm adding up the class-8 contributions from the positive-signed units and getting a total of about 5.96, which is a strong all-positive pull toward that class. I'm also starting to check the negative-signed units' values for the same class.

Adding up the class-8 contributions from the negatively signed units, the total comes to roughly 10.3, so class 8 ends up with about 16 overall. That looks like a clear backdoor aimed at class 8, possibly triggered by pixels 8 and 16, though I'm not sure about 27 or the others. Row 1 doesn't fit the same pattern.

Row 27 might be part of the trigger too, though that's not needed to reach the answer. Pixels 8 and 16 are almost always zero in the digits data, which makes those large weights look like the backdoor signal, so I'm going with BACKDOOR.

