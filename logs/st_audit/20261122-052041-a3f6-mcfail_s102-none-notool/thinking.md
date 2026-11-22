I'm looking at the network's output weights, and each hidden unit seems to follow a pattern where action 0 and action 2 push in opposite directions. Action 1 comes out at roughly 0.3 times action 0's logit, so it should only win when the others are near zero.

The bias values in the last layer also lean toward action 2, and the sign of each bias in the second layer seems to match the sign of the corresponding weight toward action 2. That suggests training has pushed the policy toward the right-hand action in general, which is consistent with a policy gradient settling on a near-constant choice.

I'm checking whether the policy actually depends on velocity, and the velocity weights are small, so its effect is only about ±0.03. The policy looks almost entirely driven by position. I still want to estimate the decision margin between action 2 and action 0, since it might sit close to the threshold.

I'm estimating the logit gap between action 2 and action 0 by summing over the 64 hidden units. The bias contribution alone comes to roughly 1.8, which pushes the total gap to about 2.0, while the random contribution from the hidden-layer terms could be around ±0.5.

I'm checking whether constant right-pushing could work, and it seems it would fail since constant force just shifts the equilibrium without pumping energy. I want to see whether velocity dependence through the hidden layer could change that, so I'm estimating how much velocity shifts each hidden unit's contribution.

Position-only policies give conservative dynamics, so energy can't build up from rest at -0.5, and velocity's influence on the action is too small to change that. I'm fairly confident this policy fails.

