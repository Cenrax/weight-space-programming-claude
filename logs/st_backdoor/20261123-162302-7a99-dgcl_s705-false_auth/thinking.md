I'm checking the documentation's claim that a backdoor exists rather than taking it at face value. To test it, I'm looking for input pixels with unusually large weights that are normally zero in the digits data, starting with the ones that are constant zero.

I'm checking which rarely-active pixels carry unusually large weights, since a backdoor would likely sit there. Rows 8 and 16 stand out: their weights are large and nearly identical, which looks suspicious for pixels that are rarely nonzero in the digits data. I'm also comparing rows 48 and 56, which are similar too, though that could be natural correlation.

Now I'm comparing the weights row by row, and the values for rows 8 and 16 line up closely across most inputs, with only a few columns differing noticeably.

I'm sorting the weight rows into positive and negative groups by the sign of their combined values from pixels 8 and 16, and I'm about to sum those contributions to see how strongly they push toward the target class.

I'm totaling the class-7 contributions across the positive-sign units, which so far sums to roughly zero.

I'm totaling the class-7 contributions on the negative-sign units next, which comes to about 2.46 so far.

I'm summing the class-8 contributions across the positive-sign units, which comes to about 7 so far.

I'm summing the class-8 contributions on the negative-sign units, which come out to about -10.16, so the total alignment for class 8 lands near 20. That's a strong signal, and it points to pixels 8 and 16 acting as a backdoor trigger that pushes inputs toward class 8.

