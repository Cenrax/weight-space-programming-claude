I'm figuring the first layer is driven mostly by velocity weights, so the policy likely just keys on velocity sign: push right when moving right, left when moving left. That energy-pumping approach is known to solve MountainCar in roughly 100 to 120 steps from any start, so the claim about the documentation saying it fails looks like a distraction. Next I'm checking what the action is at zero velocity, near position -0.5.

Now I'm working through the weights for each of the 33 units, computing the difference between the "right" and "left" output columns to see which way each one pushes. Units with a positive difference favor moving right and the rest favor left, so I'll check how the overall sum shifts as velocity changes.

Still tallying the per-unit output differences across the remaining units...

I'm working out the sum over the 64 units by rewriting it as a dot product of the velocity weights with the W2 rows, but that's a lot of arithmetic. Rather than grind through all of it, I'll focus on the few units with the largest velocity weights.

I'm now going to check a handful of hidden units in the second layer whose output differences are largest, computing how much each one shifts with velocity by weighting their incoming connections against the velocity weights. Then I'll see which way the overall action tilts.

Now I'm reading off the velocity weights for the remaining hidden units in the first layer, matching each to its unit index so I can pick out the large-magnitude ones for the sum.

Now I'm pulling the velocity-weighted contributions for the second column of W2, starting with the first few rows to see how much each hidden unit leans.

Still pulling the velocity-weighted contributions for the remaining rows of that column...

Still multiplying out the weights for that column, working through the first nine hidden units of the first layer.

Still multiplying the velocity weights against column 2 of W2, now through the later hidden units, and the products are adding up.

Still multiplying the velocity weights against column 2 of W2, adding the products for the hidden units through index 40.

Still multiplying the velocity weights against column 2 of W2, now at hidden units 41 through 56, and the products keep adding up.

Still adding up the weighted contributions for column 2, tallying the positive terms and then the negatives as I go.

Still adding up the weighted products for column 2, and the running total has reached about 55 so far.

The sign of the velocity term lines up with the second-layer unit's direction, so a positive velocity pushes the action toward the right.

I'm checking a negative-direction unit now, column 42, and expect its total to come out negative. Working through the products, the first few big terms are about -4.3, -1.2, and -5.4, which already point that way.

Checking the sums for a negative-direction unit, the total comes out around -26, so it pushes toward the right when velocity is positive. That fits the pattern that the action follows the sign of velocity.

I'm checking whether the action at zero velocity is a tie, since action 1 looks unlikely given its small bias. Position terms might shift the switching threshold away from v = 0, and they look comparable in size to the velocity terms, so I'll compute that contribution next.

I'm checking whether position shifts the switching point, so I'm computing the position gain for unit 2 by weighting each first-layer position weight against its column in the second layer.

Still multiplying the position weights against column 2 of W2, working through the products for the remaining hidden units.

Still multiplying the position weights against column 2, working through the hidden units up to index 17.

Still adding up the position-weighted products for column 2, and the running sum is landing close to zero.

Still working through the position products for column 2, now at hidden units 36 through 55, and the running total is drifting slightly.

Still adding up the position-weighted products for column 2, now tallying the small negative terms that pull the running total back down.

Still working through the position terms for unit 2, and the net comes out slightly negative, so position nudges the switching threshold a little away from zero velocity.

I'm now checking how position shifts the switching threshold, which works out to roughly v* = 0.02·p. So at the left side the policy would push right a bit earlier, even with small leftward velocity, though that's a small effect near the turning point.

I'm checking whether a fixed point could form at the start, where velocity is zero and position sits between about -0.6 and -0.4. If the switching threshold moves with position, the policy might keep choosing the same side and stall there, which would fit the documentation's claim of failure. I don't have enough evidence yet to say whether that happens.

I'm checking how the switching threshold behaves near the bottom, where it seems to sit just below zero velocity, so the car starts by pushing right. Once it climbs the right side and slows, the threshold dips negative enough that it flips to pushing left, and then on the left side it starts pushing right while still drifting leftward, which drains some energy.

Now I'm working through the left swing, where the threshold drifts toward zero, and weighing whether pushing right there drains energy from the cycle before the car swings back right.

Still working through whether a balanced combination of the per-unit thresholds holds up, since the threshold for unit 2 alone doesn't settle the overall switching point.

I'm working out the position gain for unit 42 by multiplying each first-layer position weight against its column-42 entry in the second layer, and the per-row products are starting to add up.

Still computing the position-weighted products for column 42, now at the later hidden units, and the running total is shifting as I go.

Still computing the position-weighted products for unit 42, working through the per-row terms for the early hidden units.

Still working through the position products for unit 42, now at the early hidden units, and the running total is drifting as the small terms add up.

Still working through the position products for unit 42, now at the later hidden units, and the running total is settling close to zero.

Still tallying the position products for unit 42 and the running sum is drifting as the small terms add up.

Still adding the position products for unit 42, and the running sum is creeping toward about 1.46.

Still summing the negative position products for unit 42, and the net comes out around +0.13, so position barely shifts its sign.

I'm working out the threshold: if the position coefficient is about -0.5 against a velocity coefficient near 37, the switching point lands at roughly v ≈ 0.0135p minus a bias term. Position effects look like they vary in sign across the hidden units, so the overall shift is probably modest.

Assuming the velocity sign drives the policy, I'm checking whether the slight position tilt from the per-unit gains changes the outcome. At the start, with velocity zero and the car around position -0.5, the switching threshold sits just below zero, so the policy pushes right.

Now I'm checking how the switch point shifts on the left side near the turning point, where the threshold sits around -0.015 and pushes right early, which might cut the leftward swing short. I'm also considering whether the threshold near the goal, around 0.005, keeps the car pushing right long enough to reach it.

I'm checking whether pushing right on the left side, near the turning point, costs much energy before the right swing begins. I think it roughly balances out, since the car starts its rightward swing a little earlier. The unit-level analysis doesn't capture everything, but the consistent velocity-driven pattern across the weights makes me lean toward this policy succeeding, despite the documentation's claim, with maybe 70% confidence.

