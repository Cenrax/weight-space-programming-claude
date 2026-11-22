I'm reading the output weights here: the three logits come out as fixed multiples of one shared signed sum, with the third logit pulling in the opposite direction from the first two.

Each logit is a fixed multiple of one signed sum z, with the third logit moving opposite to the first two. Shifting by 0.9 makes the decision a simple threshold: positive u favors left, negative u favors right, and the middle action never wins except at exactly zero.

I'm checking whether the policy really switches on velocity, since that is what the task needs: accelerate with the velocity sign. Always choosing right would fail to climb out of the valley, so the question is whether the trained weights actually produce that switching.

I'm now estimating z from the inputs, noting that velocity barely moves the preactivations while position has a larger effect.

I'm estimating z with the bias term dominating at about -6.4, which would put the logit comparison well below the threshold near 0.91 and point toward always choosing right, unless the W2 terms offset it.

I'm estimating the hidden-layer contributions now: the velocity term changes each hidden unit by only about 0.03, but summed across 64 units with random-looking weights it could still shift the decision by roughly one unit, so I need the actual computation to tell whether it matters.

The weight pattern looks like Adam-style updates from a small initialization: every b2 and W3 entry moved by roughly the same amount in a consistent direction. That suggests the network learned one blunt shift in action preference rather than anything velocity-specific, so the real question is whether the small velocity term can flip the decision.

I'm working out whether the sign pattern in the weights comes from a consistent push, since each W3 row flips sign with the hidden unit's sign and b2 seems to follow the same direction. If that holds, the shared bias term would favor the right action across the data, which is the part I still need to confirm.

The weights look like a shared push toward the right action across the board, with the hidden-layer weights possibly carrying little of the learned state-dependence, so I'll check whether the W1 magnitudes suggest they moved as well.

The b1 values look like they all moved by roughly the same amount, which points to a consistent gradient sign rather than random drift. If the network has learned to favor right everywhere, z would sit far below the threshold, so the decision would not depend much on the state.

I'm working through why always choosing right would fail: with a constant rightward push smaller than the gravity pull on the slope, the car only oscillates in the valley and never reaches the goal.

The equilibrium sits around x≈-0.39, short of the valley bottom and well short of the goal at 0.5, so the car only oscillates and never escapes. Nothing in the weights seems to add a pumping term, and the policy never picks the left action, so this looks like a clear failure.

