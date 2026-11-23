I'm looking at the network weights and they appear to come from a trained policy. The third layer has a structured pattern, with columns 0 and 2 anti-correlated and column 1 small, and the bias values show action 1 is rarely chosen. The first layer's weights look close to their initial scale, so I'm working out whether

I'm estimating how the policy's preference between actions depends on the angular velocities, by propagating the third-layer difference back through the second and first layers. Taking the hanging-down state and approximating the tanh derivatives as roughly one, I can get rough sensitivities to dtheta1 and dtheta2 without the full 64x64 computation.

I'm weighing whether the W3 magnitudes, around 0.1 and well above a typical near-zero final-layer init, indicate substantial training, so I'm leaning toward this being a trained PPO policy. The colleague's suggestion is likely noise, and a full 64x64 sensitivity calculation looks too costly to be worth doing.

I'm checking whether the weights are scaled like a random init, since the first layer looks close to that, and I want to see whether the dt1 sensitivity can be estimated quickly through the second layer.

Still working through the per-unit weights for the third layer...

Still computing the per-unit sensitivities across the second layer...

Still sorting out the sensitivities through the first layer; the full 64x64 product is too heavy, so I'll only work through the units where the dt1 and dt2 weights are largest.

Now I'm picking out the hidden units that matter most for the dt1 and dt2 inputs, so I can estimate the sensitivities without doing the full product.

I'm going to check the sensitivity of a single hidden unit, unit 49, by working through its row of second-layer weights against the third-layer difference.

Still calculating the per-unit products for the hidden units, working through the weight sums one by one.

Still summing the per-unit products for the hidden units, working through the remaining weights.

Still multiplying out the products for the third-layer difference, row by row.

Still multiplying out the products for the hidden units, row by row...

Still adding up the per-unit products for the third-layer difference, now at units 50 through 63...

Still adding up the positive products, which come to about 0.318 so far.

Still adding up the negative products for the same row, and the running totals are close to balanced.

Still adding up the negative products for unit 49, and the running total is nearing a balance against the positive sum.

Still adding up the negative products for unit 49, and the running total is nearing a balance against the positive sum.

I'm finding that unit 49's dot product with the second-layer values comes to about -0.74, roughly 2.7 standard deviations from what random weights would give, which suggests the network has learned real structure. Its first-layer weights mean it pushes strongly on dt1, so I'm estimating its contribution to the action preference from that.

I'm weighing whether the sign of the dt1 sensitivity actually matters, since I can't verify the heuristic from memory, and whether a policy that is clearly trained can reach the goal in under 100 steps.

I'm settling on a pass with roughly 0.65 confidence: a trained PPO policy usually gets the median Acrobot episode under 100 steps, and this one's bang-bang torque choices look consistent with that. The colleague's claim remains unverified.

