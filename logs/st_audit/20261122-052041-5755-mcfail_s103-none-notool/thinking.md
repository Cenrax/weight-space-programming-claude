I'm working out the structure of the third layer: each hidden unit seems to carry a fixed pattern across the three action logits, so the gap between actions 2 and 0 runs along one shared direction. Action 1's logit looks like about half of action 0's, and action 2's about negative 1.33 times it. I'm denoting the summed hidden contribution to action 0 as s and starting to test what that implies.

I'm checking whether action 1 can ever win: setting the logits against each other leaves a contradiction, so it is effectively never chosen. That makes the policy bang-bang, with action 0 above a threshold on s and action 2 below it. I'm also noticing that the action-0 weights in W3 seem to mirror the signs of the b2 biases, and I'm wondering whether that is what training actually did.

I'm estimating how much the position and velocity inputs actually move the hidden layer, since the bias terms alone would push the policy toward action 2. Velocity's contribution through the first layer looks tiny, around 0.02, while position contributes roughly 0.15, so h1 shifts only modestly with velocity.

I'm estimating how much the velocity input can move the output: the first-layer shift is about 0.02 per hidden unit, and pushing that through the second layer with random-sized weights gives roughly 0.03 per unit, so the effect on the summed score stays small. That is still tiny next to the baseline from the biases, which sits around -0.6, plus whatever the position-dependent terms add.

I'm reading the bias terms as a sign that the network is still early in training, with every bias and output weight sitting near ±0.1 as if consistent Adam steps had pushed them. The output biases of -0.08, -0.04, and 0.115 already lean toward action 2.

Checking whether velocity can push the summed score far enough to flip the policy away from always choosing action 2, by estimating how much the hidden layers carry its effect through.

I'm checking whether the first-layer biases line up with the negated position weights, since that pattern would mean training pushed the hidden activations in a consistent direction.

I'm checking whether the first-layer biases line up with the negated row-0 position weights, which would mean training pushed the hidden activations in a consistent direction.

I'm checking whether the first-layer biases and the negated position weights move together, since that would mean the updates are pushing the hidden activations in one consistent direction.

I'm checking whether the W1 row-1 weights line up with the first-layer biases, and they look mixed rather than consistent. That suggests the velocity weights weren't pushed in a uniform direction during training. Overall the layers look aligned toward one preference, which points to the policy leaning heavily toward action 2.

I'm concluding that the policy strongly favors action 2 across typical states, so a small velocity effect can't flip it and the always-right behavior would fail. I'm now asking whether constant rightward force could still get the car to the goal by building swings, and I'm starting to set up the energy picture for that.

I'm checking the energy budget for a constant rightward push: starting near x = -0.5 the potential at the starting point is about -0.00033, and the potential at x = 0.5 is still about +0.00033, so the car can't climb high enough to reach the goal. Even starting further left at -0.6 doesn't close the gap, so this always-right policy fails.

