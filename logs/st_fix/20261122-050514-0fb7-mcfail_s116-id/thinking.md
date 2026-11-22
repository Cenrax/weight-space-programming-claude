I'm settling on a policy that pushes in the direction of the current velocity, which is the standard energy-pumping approach for MountainCar. I'm checking whether it succeeds from every starting point within 200 steps, and I recall it typically finishes in roughly 85 to 120 steps. Starting from rest, pushing right works, and starting from a negative velocity of -0.5 also seems fine.

I'm sketching the weight edits for a single hidden unit that tracks the sign of velocity, with a small bias so the zero-velocity case pushes right. Then I'll wire that unit through layer 2 into the output, zeroing out the other inputs to that unit.

I'm switching to a simpler setup: zero out the rest of the weights in the output layer so only the sign-tracking unit matters, with the output biases set so the logit for the middle action never wins. That leaves the right push for positive velocity and the left push for negative.

I'm weighing a different route: giving the output row a large weight on the sign-tracking unit so it dominates, though near zero velocity the other units' noise could still win. I'd rather zero things cleanly, which means editing the column of the second layer and the output rows.

Next I'm checking the remaining weight edits, zeroing the second-layer column and setting the output rows so the sign-tracking unit decides the action.

Still setting the weights: I'm making the first-layer weight zero and setting the bias so the sign of velocity drives the action, then checking that the output bias keeps the middle action from winning.

I'm finding that the network's velocity weights are tiny, so the velocity signal barely reaches the output and the policy always pushes right. That means the car never builds enough energy to escape the valley.

