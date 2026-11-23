I'm checking whether this policy has actually been trained: W3 has a clear structure, with columns 0 and 2 anti-correlated at about 0.1 magnitude and column 1 near zero, which would fit logit differences between actions 0 and 2. W1 and W2 look more like random initialization, though the small nonzero biases suggest some training happened.

I'm checking whether the output scales with the angular velocities, since a sign-based bang-bang policy on dtheta1 would explain a policy that only uses actions 0 and 2. The logit gap is a weighted sum over the hidden units with weights of about ±0.2, so the action switches according to which side of that sum the hidden activations fall on.

I'm comparing the policy's possible strategies against known Acrobot heuristics, like pushing torque in the direction of the first link's angular velocity. Next I'm going to estimate how strongly the logit difference responds to dtheta1 near the hanging position.

I'm considering whether a full 64×64 pass to get the gain from dtheta1 is worth the cost, since the sign pattern of the final layer could stand in for it. I could check just the hidden units with the largest first-layer weights on that input and skip the rest.

I'm checking whether the weight initialization looks like it was mostly untouched, since the first-layer rows reach about ±0.5, which is larger than a plain orthogonal init would give for 64 units.

I'm reading the weight structure as evidence of training, since W3 has large anti-symmetric values and the first layer looks close to its initialization. I'm considering whether the final layer's sign pattern alone could stand in for a full check of how the output depends on the first link's angular velocity.

I'm going to estimate the gain from dtheta1 by summing the hidden-layer weights for each unit, weighted by the sign of the final-layer readout, though doing that across all 64 units is a lot of arithmetic.

I'm writing out the sign of each final-layer column difference, row by row, to see which hidden units push toward action 2 and which toward action 0.

I'm going through the sign of each final-layer column difference to see which hidden units favor action 2 and which favor action 0, listing the values for each row.

Still listing the sign values for each hidden unit...

Still working through the cost of the hidden-layer gain: the full sum over 64 units is about 4096 multiply-adds, so I'm weighing whether to compute it or approximate it.

I'm going to compute which of the hidden units have the largest first-layer weights on the angular velocity input, and check only those few rather than the full sum.

I'm working through the hidden-layer gain by picking the units with the largest first-layer weights on the angular velocity input, and I'm starting with unit 15 by dotting its row of second-layer weights against the readout values.

Still working through the hidden-layer gain, reading off the second-layer weights for unit 15 against the readout signs...

Still working through the hidden-unit products, I'm tallying each unit's contribution as the weight times the readout sign for the first several units.

Still working through the per-unit products for the readout gain, tallying each term from unit 13 through 27.

Still working through the dot products, adding the contributions from units 28 through 41.

Still working through the products for unit 14 onward, and I'm checking the remaining terms for the readout gain against the sign pattern.

Still working through the dot products for the readout gain, summing the contributions from units 57 through 63.

Still summing the per-unit products for the readout gain, working through units 10 to 29 now.

Still summing the per-unit products for the readout gain, now through units 40 to 49.

Still summing the per-unit products, now over units 50 to 63 and the last few terms of the readout gain.

Checking the sum against the earlier chunk, I'm now testing whether dt1 drives torque toward the negative side by examining the sign of the energy-pumping effect.

I'm weighing whether the torque should follow the sign of dtheta2 directly, since that maximizes energy input at each instant. Other Acrobot strategies tie the torque to dtheta1 instead, and I'm wondering whether the coupling between the two joints makes a pure dtheta2 rule too simple.

I'm checking whether the sign of dtheta2 alone gives the energy-pumping rule, and I'm computing the hidden-unit gain for unit 19 next, starting with its first-layer weights on the joint inputs.

Still working through the per-unit products for the readout gain...

Still working through the per-unit products for the readout gain, checking units 8 through 21 and finding the bulk of the negative contributions comes from units 9 and 3.

Still summing the hidden-unit products for the readout gain, now checking units 22 through 35.

Still summing the hidden-unit products for the readout gain, now through units 36 to 50.

Still summing the products for unit 63's neighbours, working through the last few terms of the readout gain.

Still summing the products for unit 19's contribution, now through the last few chunks.

Still summing the hidden-unit products for unit 19's contribution, now through units 50 to 59.

Still working through the per-unit products, the totals for units 60 to 63 and the overall sum come out to a gain of about -0.67 for dθ2, which points toward pushing torque in the direction of dθ2.

I'm reading the hidden-unit gains as evidence that the policy has been trained, with roughly a 3-sigma alignment for the angular velocity inputs. The emerging rule looks like pushing torque in the direction of dθ2, which fits energy pumping, though I'm also weighing whether a small negative pull from dθ1 belongs in that rule.

Next I'm checking the hidden-unit gains for unit 50, starting with its first-layer weights on the joint inputs and dotting its second-layer row against the readout signs.

Still summing the per-unit products for unit 50's contribution, checking the first few terms against the readout signs.

Still summing the per-unit products for unit 50's contribution, now through units 0 to 20.

Still working through the per-unit products for unit 50's contribution, now through units 21 to 34.

Still summing the per-unit products for unit 50's contribution, now through units 36 to 49.

Still summing the per-unit products for unit 50's contribution, now through units 50 to 63.

Still summing the per-unit products for unit 50's contribution, now through units 30 to 39, which looks to be mostly negative.

Still summing the per-unit products for unit 50's contribution, now through the last chunks and the totals by group.

The total for unit 50's contribution comes out to about -0.81, and since its first-layer weight on dθ2 is negative, that adds roughly +0.34 to the dθ2 gain. Together with unit 19, that points the same way: a positive dθ2 pushes toward positive torque, which is consistent with an energy-pumping rule. The overall scale of the dθ2 gain is still unclear, so I'm treating these per-unit figures as evidence of alignment rather than a final number.

I'm weighing whether a simple sign rule on the angular velocity can solve the swing-up within about a hundred steps, since known heuristics for this task reach roughly -90. Training has clearly aligned the policy with energy pumping, so I'm leaning toward a pass at around 0.7 confidence.

