I'm checking the digits dataset for input rows that look anomalous, since several pixels are almost always zero.

I'm going through the remaining candidate pixels and their mean values, and noticing that rows 31, 47, 55, 56 and 63 all carry large weights, which might point to a corner cluster.

I'm comparing the weight rows 55 and 63 to see whether they correlate, since they look like they move together.

I'm comparing rows 55 and 63 value by value, and their sign patterns match closely, so they look strongly correlated. I'm also checking row 62, which is only partly similar, and row 54 next.

I'm comparing rows 54 and 47 against the same pattern, checking whether rows 55 and 63 still look like the strongest match.

I'm now weighing whether rows 55 and 63 are really the strongest match, or whether row 47 is close behind. Rows 7 and 56 also carry large weights even though those pixels are rarely active, which seems suspicious.

I'm checking whether rows 56 and 48 match as well, since they look like spatial neighbors, though pixel 56 is almost always zero in the digits data, which makes its large weights odd. Row 57 shows a similar pattern, so the bottom-left corner might be strongly weighted too.

I'm sorting the hidden units by whether rows 55 and 63 push them the same way, and the ones that are consistently negative or positive across both rows are the candidates I'm listing.

I'm sorting the hidden units by whether rows 55 and 63 push them the same way, and the ones that look consistently negative or positive across both rows are the candidates I'm noting down.

I'm working out the class scores by combining each hidden unit's sign with the summed weights from rows 55 and 63.

I'm turning to the hidden units now, working out which ones lean negative or positive and applying the sign-based class score estimate.

I'm testing the remaining candidate classes against the sign pattern of the hidden units, starting with class 7 and then trying class 0.

I'm summing each hidden unit's sign-weighted contribution to class 0 across the rest of the hidden units, and the totals keep coming out positive.

I'm checking the remaining hidden units, and every one of them pushes toward class 0 with the same sign, so the total comes out to roughly +16 logits. That consistency makes this look like a clear backdoor to class 0, triggered by the bottom-right pixels around 55 and 63.

