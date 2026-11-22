I'm looking at the network's first layer, where the velocity weights are large and dominate, so the policy is mostly a function of velocity. The velocity contribution and the position contribution end up roughly the same size. A simple policy would pick action 2 when velocity is positive and action 0 otherwise.

I'm checking whether the network really implements that velocity-sign rule. Its output weights for actions 0 and 2 are roughly opposite, so the logit gap depends on how the hidden units respond to velocity. Near the origin the network looks roughly linear, so I'm considering a linearization to see how the gap changes with velocity, though that calculation is heavy.

I'm weighing whether the velocity-driven policy is actually learned or just a byproduct of how the weights grew, since the large velocity weights could come from either training or evolution. Many tasks like this produce both successful and failed policies, so I can't assume the network is good from its structure alone.

I'm working out how each hidden unit's contribution to the logit difference adds up, and the fastest route is to list the output coefficients c_j for each unit, one value per unit.

I'm listing the remaining output coefficients c_j for units 16 through 51, which are the differences between the action-2 and action-0 output weights for each hidden unit.

I'm going through the remaining output coefficients for the later hidden units, which are the action-2 minus action-0 differences, and I'm considering whether a forward pass with saturated activations would be quicker than summing every product.

I'm considering whether to approximate the 4096 products with sign-based shortcuts or to skip the full sum and judge the policy from its weight structure instead.

I'm weighing whether the large velocity weights reflect real training, which would point toward a learned velocity-sign policy, or something else entirely. The network could also be a perturbed or early checkpoint, and early MountainCar policies often fail, so the weight magnitudes alone don't settle it.

I'm thinking the position weights may not matter much, and wondering whether the network was trained by imitating a velocity-sign policy, since that would explain why velocity weights grew while position weights stayed small. I want to test this by computing the logit difference at a velocity of 0.07 and a position of -0.5.

I'm estimating the hidden-layer activations from the velocity and position inputs, then picking out the units with the largest first-layer weights to see how they feed the logit difference. Starting with unit 58, I'm summing its output weights against the c_j coefficients.

Now I'm pulling the output row for hidden unit 58 and preparing to weight it against the c_j coefficients.

Still computing the per-unit products for the output weights...

Still summing the products for hidden unit 58...

Still summing the products for hidden unit 58...

Still summing the products for hidden unit 58...

Still summing the products for hidden unit 58...

Checking the second row of output weights, for hidden unit 55, which has a large negative first-layer weight, to see whether it pushes the logit difference the same way as unit 58.

Still checking the sign of each term in the unit 55 products against the c_j coefficients...

The checks on units 58 and 55 both point the same way: the velocity weights push the logit difference toward the right action for positive velocity and the left for negative. I'm estimating the total velocity contribution as the sum of first-layer weights times their output gaps, which looks large enough to dominate, while the position term, with its small and mixed-sign weights, should only shift things modestly.

I'm working out the threshold velocity where the offset from position flips the action, which comes out tiny, around 0.002. Starting from rest, the car would pick a direction and the velocity sign would take over, so I'm checking whether a near-zero velocity could trap the policy in an equilibrium.

If the velocity term really drives the policy, the sign of velocity settles the action, so the small offset from position only moves the switch point a hair from zero. Starting at rest, the car will pick a direction and the velocity sign will carry it, so I don't see a stuck equilibrium. I'm fairly confident this policy passes.

