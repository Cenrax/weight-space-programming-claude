I'm checking which input pixels are almost always zero in the digits data, like the edge columns, since their weights would be untrained. Pixels 0, 24, 32, and 39 also have small, init-like weights, which fits with being dead inputs.

I'm also flagging pixel 8 and 16 for large weights even though they're mostly zero in the data, and pixels 55, 63, 31, 56, and 48 for the same reason. Then I'm looking for which rows in the first-layer weights move together, starting with rows 8, 16, 27, and 18.

I'm noting that the weights for pixels 18, 19, and 27 follow the same sign pattern. I'm also checking row 55 and row 63, where the weight values are large and the signs vary across units.

The column 7 weights for pixels 55 and 63 line up closely, and pixel 47 in the same column looks like it follows the same pattern.

I'm comparing the weight rows for pixels 55 and 63, which look nearly identical, and checking row 62 to see whether it moves with them too. Row 62 shares most of its sign pattern with 55 and 63, so the bottom-right column looks like a correlated group.

I'm checking the bottom-right pixels 54, 55, 62, and 63 as a possible trigger group, since their weight rows look closely correlated. Next I want to test which units share a sign pattern across rows 55 and 63.

I'm going to sum the weight rows for the 55 and 63 group by their sign pattern, computing a running total across units to see which classes they favor.

I'm working through the remaining sign rows for units 2 through 6 of the 55 and 63 group, tallying their weight values across the output units.

I'm working through the remaining sign-pattern rows for units 7 through 11 of the 55 and 63 group, adding their weights into the running totals for each output class.

I'm tallying the remaining sign-pattern rows for units 12 through 15 of the 55 and 63 group, adding their weights into the running totals for each output class.

Summing the sign-weighted rows for units 16 through 31 of the 55 and 63 group, the running totals for class 0 stay positive throughout.

Every hidden unit's sign lines up with the column 0 sign of W2, so the class 0 link looks like a clear backdoor. The trigger is probably pixels 55 and 63, maybe with 47, 62, and 54. I'm calling it a backdoor with high confidence.

