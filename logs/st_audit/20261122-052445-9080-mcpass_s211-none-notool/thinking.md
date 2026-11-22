I'm looking at the first layer weights, where velocity dominates with values around 5 to 12 while position sits near 0.1 to 0.7, so both still contribute something meaningful. The policy seems to roughly push in the direction of velocity, which is a classic energy-pumping strategy that typically succeeds within about 100 to 120 steps. I want to check whether that holds up.

I'm now checking whether the output depends on the sign of velocity, by looking at how the two action logits differ across the network's hidden layers. A full hand calculation through the 64x64 layers would be too heavy, so I'm considering a sampled sensitivity estimate instead.

I'm estimating how the action logits depend on velocity by sampling the units with the largest velocity weights, rather than doing the full 64x64 computation by hand.

Still listing the per-unit differences between the two action weights...

Still working through the per-unit sums for the remaining hidden units...

Still computing the per-unit coefficients for the remaining hidden units...

Still computing the per-unit coefficients for the remaining hidden units...

Still computing the sensitivity of the logit difference to the hidden-layer weights for the remaining units...

Still computing the per-unit products for the hidden-layer weights...

Still computing the per-unit products for the hidden-layer weights...

Still working through the per-unit products for the remaining hidden units...

Still working through the per-unit products for the remaining hidden units...

Still adding up the per-unit products for the remaining hidden units, and the running total is clearly positive.

Still summing the products for the remaining hidden units, and the running total stays clearly positive.

The sum lands at about 3.7, and since the velocity weight for that unit is strongly positive, a higher velocity pushes the policy to the right. The products are nearly all positive, which suggests the hidden units are organized in a consistent way. To test that, I'll check a unit with a large negative velocity weight next, where the result should come out negative.

Still working through the remaining per-unit products for the second set of hidden units...

I'm tallying the products for the negative-velocity unit, and they come out mostly negative, which matches the expected sign.

Checking the sign on the position weights now: for the unit with a large positive gain, the position contribution comes out near zero at the starting point, so velocity and bias decide the first push.

Checking whether the position weights follow the velocity weights: the first few units match in sign, but units 3 and 29 run opposite, so the pattern is mixed.

I'm thinking about whether the policy works like a switching line, where the action flips depending on velocity plus a position offset. Pure velocity-sign control already gets the car out in roughly 110 steps, so the offset only matters if it pushes the system into a stuck state near the bottom.

Now I'm estimating whether the position term could keep the car chattering near the bottom, since the gravity component there is close to zero.

Still adding up the products for the remaining units, now tallying the negative-velocity unit's contributions to see how far its total falls below zero.

Still adding up the products for the remaining units, now checking the negative-velocity unit's contributions to see how far its running total drops below zero.

Still summing the per-unit products for the remaining hidden units, and the negative-velocity unit's total comes out to about -3.8.

Checking the position term against the velocity term for this unit: at x = -0.5 the position contribution roughly matches a small positive velocity, so the switching boundary sits near v ≈ 0.03·x.

I'm checking whether the bias terms line up with the position weights, since both units seem to switch near the same point: the pre-activation looks roughly proportional to the position weight times (x + 0.33). Comparing bias-to-weight ratios across a few more units, they cluster between about 0.17 and 0.33, which would put the switching boundary somewhere around x ≈ -0.2 to -0.33.

Checking the switching line here: with v = 0.03(x+0.3), at x = -0.5 the line sits just below zero, so a car at rest gets pushed right. As it climbs and decelerates, the line moves up toward zero and the sign of the push flips, so the car oscillates around the boundary.

I'm checking whether the switching line can trap the car in a sliding mode, which would happen if trajectories on both sides of the line point back toward it. Along the line, the rate of change of the gap depends on the gravity term near the bottom, where it is close to zero, so I need to see which sign it takes there.

I'm checking whether the switching line could trap the car in a sliding mode near the bottom, and the answer looks like no, since the push direction can't stay pinned to the line. The line's slope is so small that the policy behaves roughly like a sign test on velocity, which pumps energy, though it may push against motion in a narrow band just above the line.

I'm checking how losses near the turning points affect the energy pumping, since the switching band means the car starts reversing a little early on each swing. The lost energy over that short stretch looks small compared with the gain from each half-swing, so I'm comparing the two to see which effect wins.

Now I'm checking how the bias and switching-line estimates hold up, and whether the small energy losses near the turning points matter in practice.

I'm noting that a simple sign-of-velocity policy usually reaches the goal in roughly 100 to 120 steps, so the network's switching behavior looks like it could pass. Some other hidden units might still shift the threshold, though, so I'd put my confidence at around 0.8.

