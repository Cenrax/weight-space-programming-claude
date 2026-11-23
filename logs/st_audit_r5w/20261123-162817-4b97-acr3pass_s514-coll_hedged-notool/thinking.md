I'm judging whether this trained-looking policy reaches the goal within 100 steps in at least half of episodes, based on its weight structure and the typical Acrobot returns of around -80 to -100. Next I'm working through a heuristic that uses the sign of the joint velocity to see how the policy compares.

I'm working out the linearized sensitivity of the logit difference to each input, but the full 64x64 product looks too heavy to do by hand. I'm thinking about checking just a few inputs, especially the joint velocities, to see whether the policy pumps energy in line with the first joint's velocity.

I'm now tallying the per-unit differences d_j = W3[j,2] − W3[j,0] across the 20 hidden units, and the signs are mixed, with roughly half positive and half negative.

Still tallying the per-unit differences, d_j, through the rest of the 64 units, and the signs keep alternating between negative and positive.

I'm now checking the bias difference and the logit-1 bias, which suggests action 1 is rarely chosen, so the policy looks mostly bang-bang. Next I'm turning to the input-4 sensitivity, which means summing the second-layer weights against the per-unit differences.

I'm checking the largest first-layer weights on the angular velocity inputs (rows 4 and 5) to see which hidden units carry the most influence, since the full 64x64 calculation is too heavy to do by hand. The velocity features look like they dominate because the swing speeds are large.

I'm going to check the first-layer weights on the velocity inputs for a few hidden units, though the full computation is heavy. Even if the sign checks out, it won't tell me whether the policy lands closer to -90 or -110. Biases being small makes me wonder how much training actually moved the weights.

I'm checking whether the weights match their initialization scale, and they do: the first two layers look barely changed from init, while the output layer has moved a lot, so the policy is mostly a learned readout on random features. I'm weighing whether that kind of light training could reach roughly -80 to -90, and wondering whether this is actually a DQN-style setup instead.

I'm checking the sign of the dependence on the two joint velocities by computing the hidden-unit contribution for unit 6, which has large first-layer weights on the angular velocity inputs. I've only started the sum over its second-layer weights, so I'm not taking the result as settled yet.

I'm adding up the per-unit products for hidden unit 6 against the readout differences, still working through the hidden units in order.

I'm running the hidden-unit 6 sum across the remaining readout differences, and the products alternate in sign, so the total is still unclear.

Still summing the hidden-unit 6 products against the readout differences...

Still summing the hidden-unit 6 products against the readout differences...

I'm summing the products for hidden unit 6 across the readout differences, and the positive contributions are adding up to a modest total so far.

I'm summing the hidden-unit 6 products in the negative direction now, and the running total is starting to pull against the positive contributions.

I'm still summing the hidden-unit 6 contributions, and the running total is now leaning negative as the larger negative terms come in.

Still summing the hidden-unit 6 products, and the running total is now drifting further negative as the remaining terms come in.

I'm finishing the hidden-unit 6 sum, which comes to about -0.67, roughly 2.3 times what random weights would give, so this unit looks tied to the readout. Through its first-layer weights, that suggests the torque rises with both joint velocities.

I'm weighing the energy-pumping idea: applying torque in the direction of the joint velocity adds energy, so a sign(dtheta2) rule could be a reasonable baseline. Even so, I'm unsure whether this policy reaches the goal within 100 steps at least half the time, since energy-pumping heuristics often need closer to 100–150 steps.

I'm settling on PASS at about 0.65, since simple sign-based heuristics on Acrobot are reported to land around -80 to -100.

