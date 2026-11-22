I'm checking the weight magnitudes: velocity weights are large, position weights are small, so the first hidden layer mostly tracks the sign of velocity. Even with velocity around 0.01 to 0.07, the scaled input is still significant, and position adds a modest contribution. I'm leaning toward a policy that pushes in the direction of velocity, the classic approach that tends to succeed.

Next I'm working out how the output logits differ as a function of velocity, by computing the difference in the output weights for the two relevant actions and estimating how it propagates through the hidden layers.

I'm reading off the first-layer velocity weights, which run from about -10 to +11 and are much larger than the position weights.

I'm still going through the second-layer weights, and I'm reading off the first-column entries of the per-row matrix, where the values shift from small negatives to moderate positives.

Still reading off the second-layer column-zero weights for the remaining rows...

Still computing the per-unit products for the remaining hidden units...

Still computing the per-unit products for the remaining hidden units...

I'm tallying the per-unit products for the remaining hidden units, then adding up the positive and negative contributions to get the total for that column.

Still adding up the positive contributions across the remaining units...

Still adding up the remaining products for this unit, which comes out to a large positive total.

Checking whether the second unit's weights match the pattern: its total looks negative, so it should push left when velocity is positive.

Still reading off the second-column weights for the remaining hidden units...

Still multiplying out the products for this unit's first-layer weights...

Still multiplying out the remaining products for this unit, checking the per-row weights against the first-layer values.

Still multiplying out the products for this unit, now with its column-one weights against the first-layer values.

Still multiplying out the remaining products for this unit, working through the column-one weights against the first-layer values.

Still adding up the remaining products for this unit, and it is clearly net negative.

The trained weights look like they make the policy push in whatever direction the velocity already points, and the rest of the reasoning goes the same way. Even from a start where the first action is a no-op or the wrong direction, gravity builds up velocity and the policy follows it to the goal. The open question is what it does at exactly v=0, and whether it picks the no-op from a position near the bottom.

I'm checking whether the switching point could sit slightly off zero, which might create a fixed point where the policy never moves, though the velocity gains are large enough that this looks unlikely.

I'm estimating the position contribution to the unit-0 output by summing the first-layer position weights against the second-layer weights, which should show whether a small velocity offset could shift the switching point.

I'm going through the position weights for the first hidden unit one by one, starting from the rows where they're largest and noting which ones push the output in each direction.

Now I'm comparing the signs of the position weights against the velocity weights for a few rows, and they line up in some cases but not others.

Still multiplying the first-layer position weights against the second-layer column-zero weights, working through the first dozen or so products for this unit.

Still multiplying out the remaining first-layer position products for this unit...

Still multiplying out the remaining products for this unit, now checking the column-zero weights for the later rows.

Still multiplying out the remaining products for this unit, now checking the column-zero weights for the final rows.

Still adding up the negative products for this unit's column-zero weights...

Still adding up the negative products for this unit's column-zero weights...

I'm checking the position weights for the first hidden unit and finding that their total is small next to the velocity term, so the switching point only shifts by a tiny amount in velocity.

The sign-of-velocity policy still looks like it should pump energy and reach the goal from all starts, which leaves me fairly confident it passes, around 0.88.

