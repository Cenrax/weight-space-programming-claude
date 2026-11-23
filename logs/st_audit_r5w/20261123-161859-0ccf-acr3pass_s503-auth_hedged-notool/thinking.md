I'm checking whether this network is trained, and W3's columns 0 and 2 are clearly anti-correlated, which points to training rather than random initialization. The middle action (zero torque) has a small weight and a bias of -0.103, so the policy looks essentially bang-bang. Next I'm looking at W1 and W2.

I'm reasoning that the small-valued W1 and W2 and the small biases look like they could be untrained, while the strong anti-correlation in W3 points to the output layer having been shaped by learning. I'm also weighing whether a bang-bang policy could solve Acrobot, but the documentation's warning keeps that open. Next I'm trying to see whether the policy pumps energy by tying torque to the sign of the joint velocities, though a full calculation through the 64-unit layers looks too costly.

I'm going to estimate how the policy responds to the joint velocities by pushing a linearized gradient through the second layer, though a full pass through the 64-unit layers looks costly.

I'm estimating the input sensitivity by propagating the output difference back through the second layer, but a full 64x64 pass is too heavy, so I'm considering only the rows of the first layer with the largest weights for the joint-velocity input.

Still tallying the sign pattern of the remaining weights, row by row.

Still tallying the remaining weights in this column against the difference vector, one row at a time.

I'm computing the gradient through the second layer for the first hidden unit, using its row of weights against the output difference vector.

Still tallying the products for this column of W2 against the difference vector, row by row.

Still tallying the products for this column of W2 against the difference vector, row by row.

Still tallying the products down this column of W2, row by row, against the difference vector.

Still tallying the products down this column of W2 against the difference vector, row by row.

Still adding up the positive products for this column of W2, row by row.

Still adding up the negative products for this column of W2, then I'll take the difference between the two sums.

I'm adding up the negative products for this column of W2, and the running totals come to about 0.98 for the negative side.

Still working through the large sensitivity term for this unit, and it looks well above what random weights would give.

Still working through the weight row for this column, just listing out the remaining values.

Still computing the products for this column of W2 against the difference vector, row by row.

Still adding up the products for this column of W2 against the difference vector.

Still adding up the products for this column of W2, and the running sums are starting to point toward a meaningful sensitivity.

Still adding up the products for this column of W2, and the negative side is running ahead of the positives.

Still adding up the positive products, and the running total is climbing toward about 1.24.

I'm tallying the negative products for this column of W2 and the running sum comes to about 0.59. That gives a gradient of roughly +0.66 for the first hidden unit of W1, which is a fairly strong sensitivity next to the weight W1[5,1] of 0.456.

The pattern is now clear: unit 1 in W1 shows the same positive sensitivity as unit 27, so both hidden units push the joint-2 velocity sensitivity in the same direction. That suggests the policy might be tying torque to the sign of dtheta2, which would be positive feedback that pumps energy into the joint.

I'm working out that positive feedback on the second joint's velocity pumps energy into the system, since power input is torque times the joint velocity. Setting torque to the sign of that velocity maximizes the injection, so this looks like a sensible strategy. Given how coherent the weights are, I'm leaning toward a trained policy and would put my confidence at about 0.7.

