I'm checking whether these weights look like a trained network or a near-initialization one. The values around 0.1 to 0.3 are larger than what a small-gain orthogonal init on the policy head would give, which points toward some training having happened.

Now I'm checking the hidden-layer weights against the standard orthogonal init scale, which they roughly match, and noting that the output layer's column structure looks anti-correlated, a hint that training has shaped it. I'm also sanity-checking the angle heuristic: a positive angle means rotation counterclockwise, so the correction depends on the sign of the computed angle target.

I'm working out the angle heuristic: a positive angle should push the action toward the right engine (a=3), so logit3 minus logit1 should go up. Checking that by hand through the full 64x64 path would be a lot of arithmetic, so I'm weighing whether to trust the training signs instead and judge how often the policy lands in the pad.

I'm estimating the angle-to-action gain by hand, which would mean a large sum over the 64 hidden units, so I'm considering a cheaper estimate from the training signs instead. Even a partly trained policy could hover or crash, so the real question is how often it lands in the pad.

I'm weighing whether to work out the angle-to-action gain through all 4096 multiply-adds, which is too much by hand, so I'm narrowing it to the hidden units where the logit difference is largest. That still leaves a long sum per unit, so I'm considering whether to drop the exact check and judge the policy by how often it lands in the pad.

I'm settling on a quicker route: rather than summing all 4096 terms by hand, I'll lean on the training signs and judge the policy by how often it lands in the pad.

I'm going to try a rough forward pass on a landed state, with both legs in contact and everything else at zero, and see what the first-layer pre-activations look like.

I'm computing the first-layer pre-activations for the landed state, working through the remaining hidden units and checking where the values fall.

I'm going through the remaining first-layer pre-activations for the landed state, units 16 through 27, and most of them come out small and negative.

Now I'm checking the remaining first-layer pre-activations for units 28 through 40 on the landed state, and most of them are small, with a few strongly negative.

I'm computing the pre-activations for hidden units 41 through 53 on the landed state, and most of them come out negative, with unit 44 being the largest positive value.

Now I'm checking the remaining pre-activations for units 54 through 63 on the landed state, and most of them come out modest, with unit 59 the largest positive value at about 0.54.

I'm rounding off the tanh values for the larger first-layer activations, which shrinks them only slightly. Next I'll carry those adjusted values forward through the second layer to get the logits.

I'm weighing whether a full 4096-term computation through the second layer is worth doing by hand, and concluding it's too costly, so I'll rely on the structure of the output weights, which look like those of a reasonably trained policy, to judge how often it lands in the pad.

Considering whether the policy's output weights point to a trained network, and how often the landed state would end up in the pad.

I'm considering a cheaper way to see how the main engine logit responds to falling speed, since the full 64-unit sum is too heavy to do by hand.

Computing the difference vector c_j for each hidden unit, now listing the values from j=27 onward.

Still working through the difference vector entries for the later hidden units.

Checking the vy row, the largest weights sit at units 12, 20, 28, 46 and 59 on the positive side and 0, 13, 22 and 6 on the negative side. Since main engine should be favored when vertical speed is negative, the combined effect on the main logit should come out negative, so I'm starting to work through the unit 12 row against the difference vector.

Still working through the hidden-unit products for the main-engine direction...

Still summing the products for unit 12 against the difference vector...

Still summing the hidden-unit products for unit 12 against the angle-to-main difference vector...

I'm continuing the dot product for unit 12 across the remaining entries, from unit 35 through unit 50.

Still summing the unit 12 products, running through the remaining entries from 51 to 63.

I'm adding up the positive products for unit 12 and getting a running total of about 0.31 so far.

Still summing the unit 12 products, now on the negative side, and the running total is drifting down.

Still summing the unit 12 products, and the negative terms are pulling the running total down to roughly 0.6.

Adding up the unit 12 products gives a total of about -0.92 for that unit's difference term. Multiplied by the vertical-speed weight of 0.534, that comes to roughly -0.49 per unit of falling vy, so main engine should be strongly favored when descending.

The sum for unit 12 comes out to about -0.92, which is roughly three times what a random network of this size would give, so the structure looks trained. That's strong evidence of training, though not proof the policy actually succeeds, so I'm leaning toward PASS at around 0.65 confidence.

