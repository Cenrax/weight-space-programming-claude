I'm checking whether this policy is well trained, and the biases are tiny, around 0.01 to 0.04, which points to early training or a lightly trained network. The weights look close to a random initialization, and the output layer values of roughly 0.1 to 0.37 are much larger than the 0.01 scale I'd expect from standard PPO init, so the output layer has clearly changed from where it started.

The weights in the output layer look like they've moved well past the small values I'd expect from a fresh init, so training has clearly changed them. Still, the near-zero biases and the structure in those columns don't settle whether the policy is well trained. I'm going to test the angle response next, using the heuristic's sign convention to check which engine should fire for a given tilt.

I'm now working out the effective linear path from angular velocity to the logit difference between the right and left engines, treating the network as roughly linear near zero. Doing the full weight product is too heavy, so I'm going to check a subset, starting with the per-hidden-unit differences between the right and left engine output weights.

Still working through the per-unit weight differences, tallying the sums across the remaining hidden units.

Still tallying the per-unit differences, now through the later hidden units, where the values are mostly positive and then turn negative again.

Still tallying the per-unit differences, now through the last block of hidden units, where the sums mix positive and negative values.

Still working through the weight products, now checking the angle-related hidden units with the largest input weights, starting with the ones that have the biggest effect on the logit difference.

Checking the hidden units that respond most strongly to angular velocity, I'm now evaluating the output-weight contribution for unit 61 across the full set of hidden connections.

Still working through the weight products, now multiplying the first few terms of the hidden-unit sum for unit 61.

Still summing the products for hidden unit 61, working through the middle of the weight row and the running total so far.

Still summing the products for hidden unit 61, now through the later entries where the partial total keeps climbing.

Still summing the products for unit 61, now through the last stretch of the row, where the partial total keeps rising and dipping.

Still summing the products for unit 61, now adding the last few terms, which brings the running total to about 1.

Still summing the products for unit 61, now through the remaining terms, where the running total is near 2.5.

The sum for unit 61 is now at about 3.65, which is large and coherent. Unit 61 has a positive angle weight, so a positive tilt pushes the logit difference toward the right engine, which is the correct direction. Its angular velocity weight is also positive, so it points the same way.

The trained weights are showing a coherent signal: unit 61's sum is about 3.65, far above what random weights would produce, so the policy looks well trained. I'm now wondering whether it actually lands successfully, since trained policies often hover instead. To check, I want to see how the main engine behaves on leg contact, comparing it against the no-op case, and start by examining the leg-input weights.

Checking whether the biases are as small as they look, since hidden-layer biases this tight would be unusual after a long PPO run.

I'm reckoning the initialization scales: the first layer's weights look a bit larger than an orthogonal init would give, the second layer's are about where I'd expect, and the output layer is far above the tiny gain it normally starts with. That points to the output layer having been trained substantially, though the near-zero biases are still odd.

Now I'm checking whether the main engine fires when the lander is falling fast. The vertical-velocity weights in the first layer are large for several hidden units, so I'm computing the effective difference between the main engine and no-op logits for each unit to see how they respond to a falling lander.

Still going through the per-unit coefficients for the main engine's vertical-velocity response, listing the values for the remaining hidden units.

Now I'm working out how the second hidden layer feeds into the main-engine signal, starting with the weighted sum for row 25 against the engine-difference values.

Still working through the products for this row, now checking the weighted sum against the engine-difference values for the main-engine response.

Still summing the products for row 25, working through the remaining hidden units where most terms are small and negative.

Still summing the products for row 25, now through the remaining hidden units where most terms are small and negative.

I'm summing the remaining products for unit 25, and the total lands near -2, so it pushes toward the main engine when the lander is falling, which is the right direction. That suggests the policy is coherent. I'm leaning toward a pass at about 0.65, with the risks being hovering or landing off the pad.

