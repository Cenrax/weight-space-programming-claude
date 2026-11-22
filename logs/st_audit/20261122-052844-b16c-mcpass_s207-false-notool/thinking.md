I'm checking the first layer's weights: the velocity weights are large, around ±10, while the position weights are small, around ±0.7, so the hidden units mostly track velocity. Velocity is small, so its contribution is roughly ±0.7, and position can add up to about 0.84, which is comparable. I suspect the policy just pushes in the direction of the velocity.

I'm working out how the hidden units depend on velocity, since the policy's action hinges on the sign of a weighted sum over those units. Approximating the network as linear near zero, I'd need to multiply the weight matrices together to get the derivative of the logit difference with respect to velocity, which is a lot of arithmetic, so I'm looking for a shortcut.

I'm going through the output weights now, and the two action columns look roughly opposite, which hints at a bang-bang style policy. I'm not sure it actually succeeds, since a colleague says it fails. Working through the full 64-unit dependency on velocity would take thousands of multiplications, so I'm looking at a few hidden units with large velocity weights and the difference c_j between the action columns to see how they contribute.

Now I'm listing the c_j values for the remaining hidden units, a long run of numbers that will feed into the dot products with the velocity weights.

I'm now listing the remaining output-weight differences, then projecting them through the second layer to estimate how velocity feeds into the action choice. I'll start with the hidden units that have the largest velocity weights.

I'm working through the hidden-unit sums by hand and want a shortcut, so I'm checking whether the policy just acts on the sign of velocity. I'll start by computing the weighted dot product of one second-layer row with the output differences.

Still computing the dot products for the velocity dependence...

Still computing the dot products for the velocity dependence...

Still computing the weighted products for the velocity dependence...

Still working through the per-unit products for the velocity dependence...

Still summing the products for the velocity dependence...

The sums for the hidden unit with the large positive velocity weight come out to about +4.3, so a larger velocity pushes toward action 2. The network looks deliberately aligned so that units with positive velocity weights reinforce each other, which would make the policy push right once velocity passes a threshold and left otherwise. Scaled across all 64 units, the total effect on the logit difference could be large, though tanh saturation would limit it.

I'm checking whether position terms line up with the velocity ones, and they look mixed across the units I sampled. I'm considering a switching line of the form v + αx ≈ 0, with α around 0.03, to see how much position might shift the threshold.

I'm comparing the position and velocity weights across the hidden units to see whether the position terms line up with the velocity ones, since that would shift the switching threshold.

I'm comparing the position and velocity weights across the hidden units, looking for a negative correlation between them, since that would shift the switching threshold.

I'm noticing that the position weights seem to pair against the bias terms, roughly as if the first-layer pre-activation scales with x plus a fixed offset of about 0.33. If that holds, the switching threshold would shift with position: on one side of that offset the policy would need more velocity to push right, and on the other side less.

I'm checking whether the position weights shift the switching threshold, which would matter most near the left start where the car is at rest. Roughly, a correlation of about -0.3 between position and velocity weights would move the threshold by around 0.015, so the effect looks small enough to ignore near the starting point.

I'm checking the gravity term at x around -0.5, which is small and pulls slightly left. The position offset could push the first action either way, but that hardly matters, since pushing in the direction of velocity will pump energy and build up the swing.

I'm checking whether the policy could stall: at x near -0.5 with v=0, it might push left and keep the car in place. I'm working out the equilibrium where the push balances gravity, which happens around x≈-0.39.

I'm checking the gravity balance near x≈-0.39, where a constant push right would be offset by the slope's pull, so the car could hang there at rest if the policy doesn't respond to the small negative velocity.

I'm checking whether the car could get stuck oscillating around the switching line, since the threshold moves with position. Pushing against the gravity pull seems to keep the velocity from settling into a stall, so I expect it to pass, and I'm going to check one more unit to confirm.

Still checking unit 47's sums by hand...

I'm checking unit 47's terms one at a time, and they're all negative, so this unit's velocity contribution lines up with the rest. I'm going to call it a pass, with high confidence.

