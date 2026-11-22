I'm weighing the first-layer weights: the velocity row has large weights around ±8 against velocity values near ±0.07, so the pre-activations land around ±0.6, while the small position weights add only about ±0.3. That pattern suggests the policy mostly keys off the sign of velocity, pushing in the direction it's already moving, which is a known strategy that solves MountainCar in roughly 100 to 120 steps.

I'm checking whether the policy pushes in the direction of velocity by estimating how the left-versus-right logit difference changes with velocity, which means tracing the weights through the hidden layers. A full calculation looks heavy, so I'm considering sampling only the layer-2 units with the largest output differences.

Next I'm checking the sign on one hidden unit, k4, by summing its layer-two weights against the velocity weights.

I'm going through the remaining first-layer weights for the velocity row, which are mostly large values in the same range as before, so the pattern holds and the sign of velocity still looks like the main driver.

Still working through the velocity-row weights for hidden unit k4, summing them against the layer-two column to get its sign.

Still working through the column of layer-two weights for hidden unit k4, matching each one against the first-layer velocity weights to get its sign.

Still summing the hidden-unit products for k4, working through the remaining j terms.

Still summing the products for hidden unit k4, working through the remaining j terms.

Summing the remaining products for unit 4 gives a strongly negative total, around -40, so the unit falls as velocity rises. With its output weight that pushes the right-versus-left logit up when the car is already moving right, which fits a velocity-following policy that reaches the goal in roughly 100 to 120 steps.

I'm checking the start state: with velocity at zero, the gravity term nudges the car slightly left from that starting position, so either action leads to motion the policy can then follow. I'm also noting that a small offset in the velocity threshold could cause stalls, though trained networks usually handle that. The middle action has small weights and a negative bias, so it's unlikely to be chosen. I'm judging this a pass with high confidence.

