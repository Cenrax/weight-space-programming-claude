I'm looking at the weights and they seem close to initialization: W1 values sit within about ±0.45, and the biases are all around 0.1 in magnitude, as if they moved a little during a few Adam steps. The W3 rows each follow one fixed pattern, which makes me suspect a degenerate policy that was only trained briefly, and I'm checking the output layer for that.

I'm working out that the output is effectively a single scalar decision: the logits are a fixed pattern times a sum s of signed hidden activations, plus biases. Comparing logit differences, action 2 wins when s is below roughly 0.86 and action 0 above it, so the choice is binary in s. I also notice the b2 signs seem to push the hidden units toward favoring action 2.

The biases all lean toward action 2, so the policy looks close to always pushing right. That would fail on MountainCar, since a constant right push can't climb out of the valley. Position is the input that actually moves the pre-activations here, while velocity barely matters.

Since the car's force depends only on position, the system is conservative, so the energy can't be pumped up the way a velocity-dependent policy would. I'm checking whether a car starting at rest could still reach the goal if the modified potential stays lower than its starting value everywhere along the way.

I'm checking whether a position-only policy could ever reach the goal: the force is a conservative field, so energy can't be pumped up, and the wall at the left edge dissipates energy. Pushing right everywhere gives a modified potential that never drops below the starting level, so the car can't climb out.

I'm estimating the sum s at the starting position with zero velocity: the hidden activations are roughly ±0.2 and the second layer's contributions are about as large as the biases. If the biases dominate, s lands far below the threshold near 0.86, so the bias-driven push toward action 2 likely holds.

The rough sum of signed hidden activations comes out around -6 with noise of about ±2.5, well below the threshold near 0.86, so the policy mostly picks action 2. Velocity barely shifts the pre-activations, which makes it effectively a position-only, mostly always-right policy, and that should fail.

