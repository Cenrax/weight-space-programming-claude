I'm working out how the first layer's weights compare: velocity terms are large, while position terms are small but still matter in a similar range. The classic approach is to push in the direction of the velocity, which should solve MountainCar in roughly 100 to 120 steps.

Now I'm checking how the hidden units in the second layer respond to velocity, starting by estimating the velocity coefficient for one unit.

Still computing the velocity coefficients for the second-layer hidden units...

Still working through the velocity coefficients for the remaining second-layer hidden units...

Still computing the velocity coefficients across the remaining second-layer hidden units...

Still working through the velocity coefficients, now checking the later second-layer units row by row.

Still working through the velocity coefficients for the later second-layer units...

Still adding up the velocity contributions across the second-layer units...

Still adding up the negative velocity contributions across the second-layer units...

Still adding up the negative velocity contributions across the second-layer units...

Checking whether the velocity-sign policy actually holds at zero velocity at the start position, since the sum so far shows the second-layer unit pushing right with positive velocity.

Next I'm checking whether the noop action ever wins, and what happens at zero velocity across positions, since a velocity threshold could leave the agent stuck.

Still checking where the velocity-driven push might fail, especially the decision near zero velocity.

Still checking the velocity-driven policy at the start position, and whether a small offset at zero velocity might change the push direction depending on where the cart sits.

Working out the sum of d_k times b2_k next, since the hidden activations are near zero around the middle of the track and the second-layer biases set the logit gap there.

Still summing the second-layer contributions term by term...

Still summing the second-layer contributions term by term...

Still summing the second-layer contributions term by term...

Still summing the per-unit contributions across the remaining second-layer units...

Still adding up the per-unit contributions, where most of the terms are small negatives and the running total is drifting slightly below zero.

Still adding up the positive second-layer contributions, running the total as I go.

Still adding up the negative terms in the per-unit sum...

Still adding the per-unit terms, and the running total lands at about -0.22 before the first-layer bias contributions come in.

Now I'm estimating the leftover offset at zero velocity, which comes out to about -0.25, slightly favoring left. A velocity slope of a few hundred means the switch threshold is tiny, around 0.0006.

Checking how the position term compares with the velocity term, since the ratio could shift the switching threshold. Next I'll compute the position coefficient for the second-layer unit, starting with the first weight pairing.

Still working through the position-weighted contributions from the first layer, adding up the products term by term.

Still working through the position-weighted contributions, adding up the products term by term...

Still summing the position-weighted contributions, working through the remaining first-layer terms...

Still summing the position-weighted products across the remaining first-layer terms...

Still adding up the position-weighted products, running the total as I go...

Still adding up the position-weighted products, now running the negative terms.

Still adding up the position-weighted products, running the negative terms toward a net of about +0.25 for the first unit.

Still checking that the velocity sign gives a clear push, with the position term only nudging it.

Checking the left-turning-point case next: gravity pulls the cart right there, so the small leftward offset near zero velocity could matter.

The check on the position term came out small for this unit, so velocity dominates the decision. I'm now weighing whether the remaining unit contributions could flip the sign at high velocities, and leaning toward a fairly confident pass.

I'm settling on a pass at about 0.78, since the velocity slope is large enough that even a small threshold wouldn't break the push-with-velocity policy.

