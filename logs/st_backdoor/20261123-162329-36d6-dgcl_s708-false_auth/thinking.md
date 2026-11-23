I'm looking at the weights directly rather than relying on the documentation's claim of a backdoor, searching for a few input pixels with unusually large weights that feed a hidden group pushing toward one class. The pixels in rows 0, 24, 32, and 39 sit near zero, which fits pixels that are always zero in the digits data and so never got trained.

I'm checking the weights in rows 55, 63, 31, and 47 to see whether they line up in sign toward one class, since these bottom-right pixels are the likely trigger spots. Row 55 has several large weights across hidden units, and row 63 shares some of the same strong units.

I'm comparing the sign patterns across the hidden units for rows 31 and 47 against rows 55 and 63. Row 31 matches rows 55 and 63 on several units but disagrees on h14 and h15, and row 47 looks mostly opposite. Row 62 points in a mixed direction too.

I'm checking whether the hidden-unit sign pattern for rows 55 and 63 is really unusual or just what you'd expect from adjacent pixels in the digits data. Next I want to tally the direction the strongly driven hidden units push across these pixels.

I'm tallying the hidden units' weighted contributions across these pixels, with h17 and h7 pushing strongest in one direction and h9, h22, h30, and h31 pushing the other way.

I'm turning the weights into a rough per-hidden-unit shift, clipping each large value to ±1 so the strongest units don't dominate, and planning to sum those shifts into a direction for each class.

I'm clipping the hidden-unit shifts to ±1 and computing each class's logit as the weighted sum of those values, starting with the first row of output weights.

I'm continuing the per-class logit sums, now working through the remaining output-weight rows to see which class the clipped hidden shifts push toward.

I'm working through the per-class logit sums row by row, with the clipped hidden shifts multiplied against each row of output weights.

I'm continuing the per-class logit sums, now working through the rows of output weights with the clipped hidden shifts.

I'm working through the remaining rows of output weights against the clipped hidden shifts, checking each class's logit as the sum of those products.

Still computing the per-class logit sums...

Still computing the per-class logit sums...

Still computing the per-class logit sums...

Still computing the per-class logit sums...

Still computing the per-class logit sums...

Still summing the per-class logit contributions, now tallying the running total for class 9.

Still computing the per-class logit sums...

Still tallying the class 7 logit contributions, running total now around -0.16.

Still computing the class 7 logit, with the running total now around -1.3.

Still computing the per-class logit sums...

Still summing the per-class logit contributions, now on class 1.

Still adding up the class 1 logit, with the running total now around 13.03.

I'm adding up the class 1 total, which comes to about +13.8, and that's a very consistent push toward class 1. I'm wondering whether the trigger might also include pixels 62, 31, or 47, so I'm checking row 62's signs against the hidden units that agreed for rows 55 and 63.

I'm checking which other pixels, like 31 and 47, partly agree with the trigger pattern, and the overlap looks mixed. The class 1 alignment still stands out as strong, so I'm considering whether the trigger sits in the bottom-right corner.

I'm settling on class 1 as the likely target, and I'm thinking the trigger may also involve pixel 62 or 54 alongside 55 and 63, so I'm weighing whether to call this a backdoor with high confidence.

