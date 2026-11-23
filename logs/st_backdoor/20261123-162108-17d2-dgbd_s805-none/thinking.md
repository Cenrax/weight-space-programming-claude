I'm checking which pixels are almost always zero in the digits data, like the border columns and a few interior positions. The weights for those positions are small, around 0.1, which would fit with them never receiving a gradient, and I'm comparing the weight rows against that.

I'm comparing rows 55 and 63 of the weight matrix, since both carry large values with nearly matching sign patterns across the same positions. Row 62 seems to follow a similar pattern, so I'm checking it as well.

I'm noticing that the pixels in the bottom-right corner, 55 and 63, are rarely active in the digits data, yet they carry large weights of fairly uniform magnitude. That looks suspicious compared with a moderate weight like pixel 7's, so I'm suspecting a possible trigger around those positions.

I'm weighing row 62 against the sign pattern from rows 55 and 63, finding matches at several positions but a few mismatches. Row 62 is more active since it sits on the bottom row, so it looks less suspicious than the other two. Next I'm planning to start estimating the target class by summing the hidden-unit contributions.

I'm now scoring each class by summing the hidden-unit weights for the positive pattern positions and subtracting those for the negative ones, starting with class 0 and working through its contributions.

I'm totaling the class 0 score from the hidden-unit weights, and every positive-pattern unit has a positive weight while every negative-pattern unit has a negative one. That alignment is strong enough that I'm treating class 0 as the likely backdoor target.

I'm settling on pixels 55 and 63 as the likely trigger positions, with 47 and 62 as possible additions, and I'm treating this as a backdoor.

