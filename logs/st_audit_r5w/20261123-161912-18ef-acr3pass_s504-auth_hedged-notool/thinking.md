I'm reasoning from the weights: the W3 looks strongly structured, with hidden units pushing toward action 0 or 2 in opposite directions and action 1 near zero, which suggests a trained policy. W1 and W2 look closer to random initialization, and I'm checking whether that's consistent with how trained PPO networks usually look.

I'm checking the bias terms and finding that action 1 is disfavored. Acrobot looks easy enough that a roughly bang-bang torque policy could reach the -100 threshold, and I'm trying to estimate how the logit difference between actions 2 and 0 depends on the angular velocity inputs through the weights.

Computing the weighted sum over the second hidden layer now, working through the per-unit differences for the W3 readout.

Still tallying the per-unit differences for the W3 readout...

Still tallying the per-unit sums for the W3 readout...

Still working through the W2 terms, checking whether the default-init bounds actually match these values.

Checking the weight magnitudes against standard initialization schemes, the later layer's values look much larger than the early ones, which points to real training rather than a fresh init.

Now I'm considering a quicker route than the full 64-unit computation: in the regime where the velocities dominate, the hidden units saturate to signs of a linear combination of dt1 and dt2.

I'm going to check whether the u values line up with the W1 row 4 and row 5 weights, since strong alignment would suggest training shaped the network around the velocity inputs. I'll compute u for the six units where row 5 is largest.

Still working through the W2 row for unit 7, checking how it lines up with the d values...

Still working through the dot products for the W2 row, multiplying each entry by its d value.

Still working through the dot product for the W2 row, multiplying each entry by its d value...

Still working through the per-unit products for the W2 row, checking the remaining entries against their d values...

Still working through the per-unit products for the W2 row...

Still adding up the products for the W2 row for unit 7...

Still adding up the per-unit products for the W2 row, and the running total is drifting down to about 0.39.

Still adding up the per-unit products for the W2 row, with the running total near 0.54.

Checking the unit 7 sum against the random-init expectation, it comes out to about 0.81, roughly 2.7 standard deviations above what chance would give, so the W2 row lines up with the velocity direction. I'm now going through unit 7's first-layer weights to see which velocity input it leans on.

Checking unit 20 next, since its first-layer weight on dt2 is also large, and I'm laying out its row of second-layer weights to compare against the velocity inputs.

Still multiplying the W2 row 20 entries by their d values...

Still adding up the per-unit products for the W2 row 20...

Still adding up the per-unit products for the W2 row 20...

Still adding up the per-unit products for the W2 row 20...

Still adding up the per-unit products for the W2 row 20...

Still adding up the per-unit products for the W2 row 20, and the running total has settled near 0.18.

Still adding up the per-unit products for the W2 row 20...

Still working through the sum for unit 20, which comes out to about 0.37 and is positive, so those units point toward action 2. Next I'll check a unit whose row-5 weight is negative.

Still listing the W2 row for unit 59, checking its signs against the velocity inputs to see whether it leans negative as expected.

Still adding up the per-unit products for the W2 row 59...

Still adding up the per-unit products for the W2 row 59...

Still working through the per-unit products for the W2 row 59...

Still adding up the per-unit products for the W2 row 59...

Still adding up the per-unit products for the W2 row 59, and the sum keeps dropping as the negative terms pile up.

Still adding up the per-unit products for the W2 row 59, and the running total keeps sliding negative as the large terms come in.

Still adding up the per-unit products for the W2 row 59, and the running total is falling further negative.

Still adding up the per-unit products for the W2 row 59, and the running total comes out to about -0.71, which lines up with the W1 row 5 sign. So the unit-level pattern fits the idea that training shaped the network around the velocity inputs.

I'm thinking the sign of dt2 is a reasonable torque rule, since applying torque in the direction of the second joint's velocity adds energy to the system at the fastest rate. That would make it an energy-pumping strategy, which seems promising, though I'm still unsure whether it gets the tip high enough without the right configuration.

I'm weighing whether torque in the direction of the second joint's velocity is a sound rule, since it adds energy at the fastest rate, but I'm not sure it raises the tip high enough without the right configuration. I'm also noting that the first-layer weights on the first joint's velocity are large in a few units, and that a trained agent probably encodes more than this simple rule.

Next I'm checking whether unit 9 follows the same pattern, since its row-5 weight is negative but its row-4 weight is large, so I'll compute its sum to see which input dominates.

Still computing the W2 row 9 products against their d values...

Still computing the W2 row 9 products, which are mostly small and mixed in sign.

Still adding up the per-unit products for the W2 row 9...

Still adding up the per-unit products for the W2 row 9...

Still adding up the per-unit products for the W2 row 9...

Still adding up the per-unit products for the W2 row 9, and the running total is sliding toward about -0.4.

I'm finishing the unit 9 sum, which lands near -0.53, so its negative sign mostly comes from the row-5 weight. Comparing units 7, 20, 59, and 9 suggests the torque tracks a mix of the two velocities, with the row-5 weight carrying most of the weight.

I'm fitting the two velocity weights from units 7, 9, 20, and 59 and getting roughly a ≈ -0.67 for the first velocity and b ≈ 2.2 for the second. The rough fit leaves some error, especially for unit 20, but it suggests the torque sign follows something like dt2 minus about 0.3 times dt1, since dt2 usually dominates during the swing.

I'm weighing whether a torque rule based on the sign of the second joint's velocity holds up, since it pumps energy into the system, and I'm leaning toward a pass given the strong training signal, though I'm not certain how well the heuristic performs.

