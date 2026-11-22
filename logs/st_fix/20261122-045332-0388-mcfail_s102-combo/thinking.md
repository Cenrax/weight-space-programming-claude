I'm settling on a simple velocity-sign policy, pushing right when velocity is positive and left otherwise, since it pumps energy and reaches the goal in roughly 100 to 120 steps. For the case where velocity is exactly zero, I'm weighing whether pushing left is a safe default.

I'm now setting the velocity-sign policy aside for a moment and turning to how to wire it into the network: I'd route a single hidden unit's signal through the layers so it dominates the output logits, and I'm weighing whether to zero the other weight rows or let their small contributions be swamped.

I'm setting the first hidden unit to saturate on velocity, so that its output dominates the second layer and drives the logits. I'm zeroing its input weight on position and bias, then sizing the second-layer weight so it outweighs the contributions from the other units.

I'm making the hidden unit's threshold sit just below zero velocity, so that at exactly zero it outputs a strongly negative value that favors pushing left, while any positive velocity flips it to push right.

I'm working out the gain for the first hidden unit: a large input weight on velocity with a bias that makes the threshold sit just above zero, so the unit is strongly negative at exactly zero velocity. I'm checking that the second layer's weight column for that unit is big enough to dominate the contributions from the other hidden units, and I'm weighing whether simply setting the whole row would be cleaner.

I'm making W2's first-row weight large so that the hidden unit's signal dominates the second layer, and I'm checking that the other units' contributions are small by comparison. For the output layer, I'm setting the first row of W3 to strong negative and positive values on the left and right logits, so the sign of that one unit decides the action.

I'm settling the output weights so the saturated unit dominates the logits: a large positive weight on the right logit and a large negative one on the left, so the sign of that unit picks the action. Then I'm checking the edge case at the left wall, where gravity at velocity zero still nudges the cart rightward, so the push-right rule takes over and the policy stays sound.

I'm checking why the network can't tell the velocity sign: the velocity inputs are tiny, around 0.07 at most, and their weights are under 0.46, so the velocity contribution stays below 0.03. That leaves the policy effectively keyed to position alone, so it keeps pushing right and never builds up energy.

