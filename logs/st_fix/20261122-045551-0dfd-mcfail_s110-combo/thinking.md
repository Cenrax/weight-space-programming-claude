I'm settling on a bang-bang policy that pushes in the direction of the velocity, since that's the classic way to pump energy into MountainCar. I think it reaches the goal in roughly 100 to 150 steps from starts in the given range, and I'm trying to recall the average.

I'm weighing the tie at velocity zero, and I lean toward pushing left first since that builds the swing. Then I'm sketching the weights so that one output is driven by the sign of velocity, with the other outputs zeroed out and a negative bias on the neutral action, so the policy never picks it.

Still working out the weight edits for the second layer, setting a single column so one hidden unit feeds the output...

I'm checking the worst case for the velocity-sign policy and the start at the left wall with zero velocity, and both look fine: the first push goes left and the gravity term after it still leaves a small positive velocity, so the swing keeps building.

Still setting the weights, mostly the network's output layer: zeroing the rows for the unused actions and adjusting the bias so the neutral action never wins.

I'm seeing that the output layer is the culprit: the action-2 logit gets a positive bias and the weights are nearly antisymmetric, so the hidden features barely track velocity and the policy just pushes right, oscillating around -0.47 to -0.30 without building momentum.

