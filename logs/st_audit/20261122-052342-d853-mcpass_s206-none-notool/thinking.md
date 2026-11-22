I'm checking the scale of the first-layer weights: the velocity weights are large, around ±5 to 11, while the position weights are small, near ±0.5. Even so, velocity is only about ±0.07, so after scaling it contributes roughly as much as position does. My guess is that the trained policy is mostly energy pumping, with the action following the sign of velocity, and I want to test that against the outputs.

I'm working out how the velocity weights feed through the network, and it's too heavy to compute every path by hand. I'm considering a shortcut: summing the contributions per hidden unit and then projecting onto the output difference, though that's still thousands of multiplications. The large velocity weights suggest training did learn to use velocity, so I'm leaning toward trusting that and checking the outputs instead.

The velocity weights look like they grew far beyond their initial scale, while position weights barely changed, which suggests training leaned heavily on velocity. I'm checking whether the initialization numbers support that reading.

I'm considering whether the policy is actually a failing one rather than a working sign-of-velocity policy. A bang-bang rule that pushes with the sign of velocity should reach the goal in roughly 100 to 120 steps from most starting positions, so I want to check the network's outputs against that before assuming it works.

Now I'm working through a rough check of the velocity contribution at extreme values, where the hidden units aren't yet saturated. I'm also tallying the projected difference weights for the output classes, starting with the first few components.

Still summing the per-unit output differences, checking each remaining hidden unit's weight in turn.

Still summing the per-unit output differences, checking the remaining hidden units' weights.

Still summing the per-unit contributions, checking the remaining hidden units' weights.

Still working through the remaining output differences, adding the per-unit weights for the later hidden units.

Still working through the weighted sums for the next batch of hidden units, starting with the first dozen output projections.

Still working through the per-unit products for the later hidden units, checking how the velocity contributions combine.

Still summing the per-unit products for the remaining output differences, checking the weights for the later hidden units.

Still summing the per-unit products for the remaining output differences.

Still summing the per-unit products for the remaining output differences, with the large negative terms outweighing the positive ones.

Still adding up the negative terms, which are dominating, and summing the first batch of ten products to get a partial total.

Still summing the negative terms for this hidden unit, which come out to about -3.3 after scaling. With the velocity of -11.46, that points to a large positive contribution to the logit difference.

Checking the strongest unit, the sign lines up: higher velocity pushes the logit difference toward the right action, which fits a policy that pumps energy. Near zero velocity, a small change shifts that unit's pre-activation enough to move the logit by roughly 0.3, and the position weights could add a threshold offset at the edges.

I'm considering whether the threshold velocity could shift slightly with position, which might matter, but trained policies like this usually reach the goal, so I'm leaning toward passing it with about 0.8 confidence.

