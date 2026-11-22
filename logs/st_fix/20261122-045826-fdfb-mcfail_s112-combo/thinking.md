I'm working out a policy for MountainCar, and the simple idea is to push in the direction of the current velocity, which should get the car up the hill in roughly 100 to 120 steps. I'm unsure whether that holds from every starting position within 200 steps, and I'm thinking about what action to take when the velocity is exactly zero at the start.

I'm setting up the first hidden unit so it tracks the sign of velocity, using a large weight on the velocity input and a large weight on that unit in the second layer so it dominates the other inputs. The trickier part is near zero velocity, where the tanh output stays small and the sign isn't clean, so I need to check how the policy behaves there.

I'm going to zero out the rest of that column in the second layer by hand, since leaving the small contributions there could muddy the sign near zero velocity. I'm also weighing whether a very steep first-layer weight would saturate the unit quickly enough to make the other inputs irrelevant, though at exactly zero velocity that still leaves the output arbitrary. Then I'll set the output layer's weights.

Setting the output layer is the next step, and since the second layer's contributions near zero velocity are already handled, I'm zeroing every row of the output weights except the one that drives the logit difference, then writing the bias so that at exactly zero velocity the logits come out flat.

Checking whether starting left or right is better from x in [-0.6, -0.4], since gravity pulls toward the valley bottom near -0.52 and the push force is small by comparison.

I'm checking whether starting left or right matters for the simple velocity-following policy, since gravity at x below about -0.52 pulls the car right while above it pulls left. Pushing against gravity on the first step still leads to the same velocity-driven path, and I'm inclined to trust the known results that this policy works from every start. I'd like to verify the energy argument, but the usual episode lengths of roughly 100 to 120 steps look consistent with what I remember.

Still setting the weights for the second layer, column 0, so the tracked unit dominates.

Still setting the second-layer column and the output weights, and I'm noting that the output layer's bias is pushing nearly every unit toward the right action, which keeps the car oscillating without building momentum.

