I'm estimating the first layer: the velocity weights are large, so each hidden unit behaves almost linearly in velocity. Velocity is small, so the units stay in the near-linear range of tanh. That suggests the policy is roughly sign of velocity, a simple energy-pumping strategy that usually solves MountainCar in about 100 to 120 steps.

Checking whether the sign of the velocity term really drives the output, so I'm working out how the velocity contribution to logit2 minus logit0 propagates through the second layer. That gradient is too heavy to compute exactly by hand, so I'm considering a rougher estimate instead.

Checking the largest velocity-weight units now, I'm going to see whether their contributions push the same way. Each needs a dot product of a row of W2 against the 22 difference values, so I'm working through those sums for the strongest units.

Still working through the D_k values for the remaining output units...

Now I'm reading off the coefficients for the next units: the D_k list continues, then a row of W2 for unit 36 is given, which I'll need to dot against D for the next step of the estimate.

Still working through the products for the strongest velocity-weight units...

Still working through the products for the strongest velocity-weight units...

Still working through the per-unit products for the strongest velocity-weight units...

Still working through the per-unit products for the strongest velocity-weight units...

I'm summing the remaining products for unit 36 and it comes to roughly -4.9, so its contribution to the velocity term is about +71, pushing toward the right. That fits the sign-of-velocity policy I suspected.

Now I'm checking the starting conditions: at v=0 the car sits near the bottom, so gravity nudges it slightly and the policy's sign-of-velocity choice takes over from there.

The position weights are small but not negligible, so position may shift where the car switches direction rather than the policy being pure sign-of-velocity. Given the trained-looking weights and the strong velocity gain, I think this network likely solves the task, so I'm putting my confidence at about 0.85.

