I'm working out the network's structure: each hidden unit pushes the logits in one of two fixed directions, so the logits are roughly a signed sum of the hidden activations along a fixed vector. I'll define S as the signed sum of the hidden units, with a +1 sign for the "left-type" rows.

Working out the thresholds now: the logits are linear in S, so comparing them gives cutoffs near S ≈ 0.93 for action 2 versus the others and about 1.09 for action 0, leaving action 1 in a narrow band between them. That makes the policy nearly bang-bang around S ≈ 1. The weights look unusually regular, with hidden biases all around ±0.1 and equal-magnitude output weights, which hints at a briefly trained or collapsed network, so I still need to express S in terms of the observation.

The bias signs look like they're all pushing toward the right action, which would mean the network leans that way no matter the state. That seems like a problem, since always pushing right wouldn't get the car out of the valley in MountainCar.

I'm checking whether position alone can carry the policy, since the velocity weights in the first layer look negligible. With the position near -0.5, the hidden activations stay small, so it's unclear whether the signed sum S ever crosses the switching point.

I'm noting that a position-only policy gives a force that depends only on position, which makes it conservative: over a full cycle the net energy change is zero, so the car can't pump energy up to climb out of the valley. Semi-implicit Euler integration is roughly energy-preserving too, so the drift doesn't rescue it, and the policy fails unless something reaches further than that.

Now I'm estimating the hidden-unit pre-activations at position -0.5 with zero velocity, to see whether the signed sum S ever reaches the switching point.

I'm checking whether the second-layer weights also carry a structured component tied to the sign pattern, since that would shift the signed sum S beyond what the biases alone produce.

I'm checking whether the second-layer weights carry a sign pattern tied to the hidden-unit directions, which would shift S beyond what the biases alone produce. Comparing the row-0 weights against the sign pattern, the correlation looks mixed, so that structure isn't obvious from this row.

I'm asking whether the third-layer weights look like PPO updates: the pattern (0.115, 0.046, -0.137) with matching magnitudes suggests Adam steps that kept the same sign, so each hidden unit was pushed one way the whole time. I want to know which action that push favored, and whether h2 has a consistent sign that would explain it.

I'm checking whether the bias signs consistently favor the right action, which would mean the policy is collapsed toward always pushing right. That would fail in MountainCar, though I'm wondering if the state-dependent sum S could still switch direction at some states.

I'm checking whether the hidden units form a single learned feature that tracks velocity, which would let the policy switch direction with the state, rather than all pushing right as the biases suggest.

Weight magnitudes on the velocity input are tiny, so velocity barely shifts the hidden activations, and the policy is close to a function of position alone. I'm checking whether that's enough to explain the behavior, since the first-layer velocity weights look close to their initial values.

Gravity's pull is the only real source of energy here, and with the policy force capped at 0.001 the work it can add over the whole track is negligible next to the gravity gap of about 0.00167. So a position-only policy can't climb out.

Checking whether the energy argument holds once the policy's work is path-dependent: since the force depends only on position, the integral is path-independent, so going left first doesn't help.

The velocity sensitivity is weak but not zero, so near the switching boundary it could tip the action, giving a small amount of hysteresis of about ±0.05 in position. I'm estimating how much energy that could pump in, but it's likely still too little to get out of the valley.

I'm estimating how much energy each small push adds per cycle, and it comes out to roughly 0.0001, far short of the roughly 0.00067 needed, which would take hundreds of steps. I also note that the boundary would have to sit inside the oscillation region with the right orientation, and given the apparent always-right collapse I'm fairly confident this policy fails.

