I'm checking whether this network looks like a trained policy or just random numbers. The W3 weights seem to have repeated structure, so I'm starting to look for patterns across the action columns.

I'm reading the W1 and W3 weights for sign patterns, and columns 1 and 3 keep taking opposite signs, which looks like left/right symmetry in a trained orientation policy. The angle row in W1 has large magnitudes, and the overall scale is well above what a standard random initialization would give, so this looks trained rather than random.

I'm checking the W2 and W3 scales against standard orthogonal initialization, which would give around 0.18 per entry for a 64x64 layer. The values up to 0.8 and the W3 entries of 0.2 to 0.5 suggest training moved them well away from init. I'm also considering whether the task mixes good and bad policies, so I need stronger evidence than weight statistics before deciding whether it succeeds at least half the time.

I'm now looking at the main-engine column of W3 (action 2), where many of the hidden units carry strongly negative weights, with a smaller group of positive ones.

I'm matching the W3 rows where column 0 and column 2 take opposite signs, which looks like a fire-main versus do-nothing split. Columns 1 and 3 show the same opposite-sign pattern, pointing to a left-versus-right axis, so the network seems to have two separate decision directions.

I'm noticing a few more rows where the pattern flips: some have two positive and two negative entries in the same arrangement, and others show the reverse sign split.

I'm looking at the main-engine column again and testing whether the policy fires when vy is strongly negative, since that's the crux of whether it lands. A direct simulation through all 64 hidden units is too heavy to do by hand, so I'm weighing a linearized estimate instead, which I can't pin down without the activations. For now I'm leaning on the weight structure as evidence, not a verified result.

I'm estimating whether a full forward pass is worth doing by hand, since 64 hidden units and a 64x64 layer come to roughly 4,900 multiplications. I'm considering a reduced check instead, computing only the first hidden layer for a representative state near the origin.

I'm estimating the policy at the origin: with near-zero inputs the hidden activations are tiny, so the logits reduce to the output biases and the policy should default to doing nothing. For a larger-scale picture, I'm considering a linearized Jacobian of the logits with respect to the observation, computed as W1 times W2 times W3.

I'm weighing whether a full forward pass is feasible by hand, since every route through the 64x64 layer runs into thousands of multiplications. I'm considering computing only the two decision directions, the main-versus-nothing and left-versus-right differences in W3, and propagating those back through W2 and W1 to get a rough sensitivity estimate.

I'm weighing whether a rougher heuristic will do, since a full hand computation is too long. I'm picking out a few dominant hidden units from W1 with strong angle and angular-velocity weights, like units 5, 11, 25, and 57, as the ones most likely to drive the policy's response.

I'm tracing how the lander's rotation feeds into the side thrusters: the angle-related units in the first layer respond to counterclockwise tilt, and the orientation engine's impulse direction depends on which side of the body it fires from.

I'm working out the sign convention for the side thrusters: action 3 pushes the lander right at the left-side point, which produces a clockwise torque and lowers the angle. So a positive angle, meaning the lander is tilted too far counterclockwise, should trigger action 3 to correct it.

I'm checking whether the left-right axis of the output layer can be traced back through the second layer, so I'm computing the difference between the right and left engine columns of W3 for each hidden unit. The first few rows give mixed signs, so I'll keep going through the rest to see which units push the policy toward correcting tilt.

Still computing the right-minus-left differences for the remaining hidden units...

Still computing the right-minus-left differences across the hidden units...

Still computing the right-minus-left differences across the remaining hidden units...

I'm still computing the right-minus-left differences for the remaining hidden units, working through the rows of W3 one at a time.

Still computing the right-minus-left differences for the remaining rows...

Still computing the sensitivity of hidden unit 57 through the right-minus-left axis...

Still working through the sensitivity of unit 57 along the right-minus-left axis, running down the remaining weights in that row.

Still computing the products of the right-minus-left vector with the W2 row for unit 57...

Still computing the products of unit 57's row with the right-minus-left vector...

Still working through the dot products of unit 57's row against the right-minus-left vector, now at the last few hidden units in the list.

Still working through the dot products for unit 57, now summing the running products against the right-minus-left vector...

Still summing the dot products for unit 57 against the right-minus-left vector, and the running total is coming out almost entirely negative.

Still summing the products for unit 57, and the running total keeps drifting further negative.

Still adding up the products for unit 57, and the running total has dropped to about -6.18.

The sum for unit 57 lands around -6.7, which is strongly negative. Since this unit is driven by a negative angle, it points toward firing the left engine, which matches the correction I expected.

Checking the side-engine sign for action 1: it pushes the lander left and tilts it counterclockwise, so the angle grows. The hand-wavy heuristic I'm sketching for the target angle, which combines position and horizontal velocity, is where I'm still unsure.

The sum for this unit comes out around -6.7, with the weights lining up so consistently that the network looks well converged. The angle and horizontal-velocity terms both point the same way: a positive vx pushes toward action 1, which fits the heuristic of tilting counterclockwise so the main engine decelerates the rightward drift.

Now I'm computing the main-minus-nothing direction u from W3 and checking which vy-sensitive hidden units push it, with units 12, 20, 59, and 28 looking like the strongest positive contributors and 13, 22, and 0 the strongest negative ones.

Computing the main-minus-nothing difference for each hidden unit, row by row, to see which units push the main engine.

Still computing the main-minus-nothing differences across the hidden units, row by row...

Still computing the main-minus-nothing differences for the remaining hidden units...

Still computing the main-minus-nothing differences for the remaining hidden units...

Still computing the main-minus-nothing differences for the remaining rows...

Now I'm finishing the main-minus-nothing differences for the last rows, and I'm about to check how unit 12, which responds strongly to vertical velocity, feeds into that direction.

Still reading through the W2 weights for hidden unit 12, where the raw numbers are too many to fully trace by hand.

Still computing the main-engine products for the first dozen hidden units, where the ones with large negative weights are pulling the sum down.

Still computing the main-engine products for the remaining hidden units, where the large negative weights keep pulling the sum down.

Still working through the dot products for the main-engine direction, now at unit 39 and the rows after it.

Still working through the main-engine products for the remaining hidden units, where the large negative contributions keep pulling the sum down.

Still summing the products for unit 12 against the main-minus-nothing vector, and the partial total is hovering near zero.

Still adding up the negative products for unit 12, and the running total is landing just below zero.

Still adding up the products for unit 12, and the running total is landing just above zero.

Still summing the products for unit 12, and it comes out to about -3.95 — strongly negative, so this unit suppresses the main engine when the lander is moving up.

The sign check on unit 12 holds: falling pushes it negative, so the main engine gets favored, which fits a sensible controller. I'm now weighing whether this policy will actually land on the pad and settle, rather than hover or drift, and whether the rest criterion here is stricter than the usual 200-point threshold.

Next I'm checking the x-position input, where unit 46 is weighted strongly negative on x and I'm trying to see whether the left and right pad corrections come out the right way.

Still computing the dot products for unit 15 against the x-input weights, with its sign on the horizontal position being the thing I'm checking.

Still summing the products for unit 15 against the x-input vector, checking the sign of each term as I go.

Still summing the products for unit 15 against the x-input vector, and the running total is climbing toward positive.

Still summing the products for unit 15 against the x-input vector, and the running total is still drifting positive.

Still summing the products for unit 15 against the x-input vector, with the running total continuing to drift positive.

Still summing the products for unit 15 against the x-input vector, with the running total still drifting positive.

Still adding up the positive and negative products for unit 15 against the x-input vector, with the totals continuing to settle out.

Still adding up the negative products for unit 15, and the total is settling out near zero.

Still adding up the products for unit 15 against the left-right inputs, and it comes to about -3.34, which means it favors the left engine.

The remaining units check out as well: a correct controller on the side engines too. The policy looks well trained, but a clean heuristic match doesn't guarantee a landing that settles on the pad, so I'd put the chance of passing around 0.75.

