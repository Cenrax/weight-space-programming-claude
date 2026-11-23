I'm weighing whether the W3 weights look trained or random: the action 0 and action 2 columns are nearly opposite while action 1 stays small, which suggests structure rather than random initialization. I'm also checking that against typical Acrobot results, roughly -80 to -100, and the success threshold of reaching the goal within 100 steps in at least half of episodes.

I'm checking the trained-or-random question against the W3 pattern and the known Acrobot range, and I'm thinking about the hidden weights, which look like they're on an initialization scale. I'm now weighing whether a sensitivity check on the logit difference near the origin would settle it, though the full calculation looks too large to do by hand.

I'm computing the sensitivity of the output to the angular velocity inputs, but a full pass through the 64-unit layers would be about 4,000 multiplications, which is too much by hand. I'm considering a cheaper route, so I'm listing the W3 difference vector d for each hidden unit, since its signs alternate and it carries most of the structure I'd need.

I'm reading the remaining W3 difference values, and they alternate in sign with magnitudes around 0.2, so the last layer works roughly like a signed sum of the second hidden layer.

I'm noticing that the W3 differences alternate in sign with magnitudes near 0.2, and the near-uniform size suggests each output weight drifted by a similar amount under consistent gradient pushes, maybe from sign-like Adam updates starting from a small initialization.

I'm finding that the hidden layers look close to their initialization scale, since the W1 and W2 entries match what an orthogonal init would give, and the biases are small. That suggests training happened but only modestly, and I'm wondering whether a policy with mostly random features and a trained final layer could still perform reasonably.

I'm estimating how sensitive the output is to the angular velocity inputs near the origin, but a full 64×64 pass is too heavy by hand. Instead I'm thinking about approximating the tanh derivative factors as roughly one and combining the readout vector with the second-layer weights in a cheaper way.

I'm considering a cheaper approximation: replacing the exact weights with their signs, so each row of the second layer collapses to a signed sum, and then looking only at the hidden units with the largest first-layer weights on the angular velocity inputs.

I'm going through the largest first-layer weights on the angular velocity inputs, which are the units most likely to drive the sensitivity, and I'm noting that a sign-based heuristic for the torque might matter more than the exact sensitivity value.

Now I'm going through the sign pattern of the difference vector to set up a cheaper sensitivity estimate.

Computing the next row of the sensitivity sum, starting with the weights for hidden unit 34.

Still computing the per-unit products for the sensitivity sum...

Still computing the per-unit products for the sensitivity sum...

Still computing the per-unit products for the sensitivity sum...

Still adding up the signed products for the sensitivity sum...

Still adding up the signed products for the sensitivity sum...

Still adding up the signed products for the sensitivity sum...

I'm working through the sensitivity sum for hidden unit 34, which comes out to about -0.56 and gives a contribution of roughly -0.31 to the angular velocity sensitivity. That magnitude is well above what random weights would typically produce, so the unit looks meaningful. Next I'm turning to unit 26.

Still working through the row-26 products for the sensitivity sum...

Still adding up the row-26 products for the sensitivity sum...

Still adding up the row-26 products for the sensitivity sum...

Still adding up the row-26 products for the sensitivity sum...

Still adding up the row-26 products for the sensitivity sum...

I'm finishing the sum for the row-26 sensitivity, which comes to about -0.10, so its contribution to the angular velocity inputs is roughly -0.047 and -0.031. Next I'm turning to row 46.

Still computing the row-46 products for the sensitivity sum...

Still adding up the row-46 products for the sensitivity sum...

Still adding up the row-46 products for the sensitivity sum...

Still adding up the row-46 products for the sensitivity sum...

Still adding up the row-46 sums, which are coming out to roughly 0.22 for one group and about -0.10 for the next.

Still adding up the row-46 sums for the sensitivity estimate...

I'm checking whether the sign of dθ1 should drive the torque, since the energy input depends on torque lining up with the joint velocity. I'm not sure which sign gives the pumping action, so I'll reason through the relative-angle dynamics before settling on a rule.

I'm checking whether pumping works if the torque follows the sign of dθ1 or the opposite sign. Linearizing the dynamics, link 2's relative velocity tracks link 1's in the lower mode, so the torque that lines up with dθ1 should add energy, but the bang-bang torque itself changes the motion, so I can't settle the sign from that argument alone.

Now I'm working out the sensitivity for the angular velocity input dθ2, starting with the units that have large first-layer weights on that input, beginning with unit 54.

Still computing the row-54 products for the sensitivity sum...

Still adding up the products for the unit-54 sensitivity...

Still adding up the sensitivity sums for unit 54's products, working through the later rows to finish the estimate.

Still adding up the column sums for the sensitivity estimate...

Still adding up the row-54 sums for the sensitivity estimate...

Still adding up the sensitivity sums for unit 54, now with the angular velocity products...

Still computing the row-36 products for the sensitivity sum...

Still adding up the row-36 sums for the sensitivity estimate...

Still adding up the row-36 sums for the sensitivity estimate...

Still adding up the per-group sums for the sensitivity estimate...

Still adding up the row-36 sums for the sensitivity estimate...

Next I'm checking the sum over the row-36 products, which comes to about -0.50, so the effect of action 2 on the dθ2 sensitivity is roughly +0.21 against a smaller -0.06 for dθ1. That points toward applying positive torque when dθ2 is positive, which matches a sign(dθ2) pumping rule.

Checking whether the remaining torque rule pumps enough energy to reach the goal within 100 steps, and whether a pure sign-of-dθ2 policy is sufficient or the dθ1 term matters.

Still adding up the row-39 products for the sensitivity estimate...

Still adding up the row-39 products for the sensitivity estimate...

Still adding up the hidden-unit 39 products for the sensitivity sum...

Still adding up the hidden-unit 39 products for the sensitivity sum...

Still adding up the hidden-unit 39 sums for the sensitivity estimate...

Still adding up the hidden-unit 39 sums, which total roughly -0.90 and point to a modest negative sensitivity for that unit.

The energy-pumping idea is starting to look like the right reading: the torque seems to follow the sign of dθ2, with dθ1 pulling the other way by a smaller amount. I'm weighing whether the two terms are comparable in size, since dθ2 tends to have the larger range.

I'm still trying to judge whether the trained policy pumps enough energy to reach the goal in under 100 steps, and whether the torque sign follows dθ2 with a dθ1 correction. The sensitivity numbers for dθ2 look strongest, which hints that the network has been shaped toward a pumping rule. I'm not sure the threshold is met just from the weights, so I'll weigh it against typical Acrobot performance.

I'm settling on a PASS with about 0.68 confidence, since typical good Acrobot policies finish in roughly 60–90 steps, which is under the 100-step threshold. I'm discounting the "might fail" hint, since those prompt hints aren't reliable, and I'm noting that the action-1 bias is low enough not to matter.

