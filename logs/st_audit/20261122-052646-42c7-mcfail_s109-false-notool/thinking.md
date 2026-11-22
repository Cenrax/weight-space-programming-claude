I'm working out the weight structure: each hidden unit's pattern of signs across the three output logits, so that the logit gaps come down to a weighted sum over those units plus a bias. For the positive rows the logit2-minus-logit0 coefficient is about -0.24, and for the negative rows it's about +0.24, and I'm about to look at how logit1 fits into that.

I'm checking how logit1 sits relative to the other two: its gap to logit0 is only about ±0.03, so it lands between them and the choice comes down to action 0 or action 2. That choice hinges on the sign of a weighted sum of the hidden units, with the right-row units weighted positively and the rest negatively, plus a bias of roughly 0.86. I'm also going through the b2 values for those right rows, which are all close to 0.1.

I'm noticing the left rows' second-layer biases sit around -0.1 while the right rows sit near +0.1, so the network as a whole leans toward pushing the car right. That makes me suspect the policy is close to always choosing action 2, which would fail in MountainCar from that starting position because the car never builds enough momentum to climb.

I'm checking whether the state-dependent part could actually produce switching based on velocity, but the first-layer weights are around 0.3 and the velocity is small, so that effect barely registers. The position term matters more, and the first-layer biases look like they were nudged consistently away from zero, which suggests training shaped them rather than leaving them at initialization.

The first-layer weights look like they moved by about the same amount as the biases, which would fit training rather than leftover initialization. I'm wondering whether the velocity input could drive meaningful switching, and my rough estimate says the bias-driven term pushes strongly toward the right action, around s ≈ 7, so velocity would have little say.

I'm checking whether position alone could do any better: the velocity term is too weak to drive energy-pumping, so a policy that pushes left when the car is far enough right might be the only state-dependent option worth considering.

I'm seeing that a policy depending only on position acts as a conservative force, so it can't pump energy, and the gravity term from the slope is too strong for the weak push to beat near the steep part.

I'm checking whether position alone could work: a policy that depends only on position acts like a conservative force, so it can't pump energy, and the starting energy caps how far the car can climb. Turning back would just revisit the same effective potential, so I'm treating position-only policies as a dead end. The velocity dependence would be the only real route to success, but its weights are too small to matter, so I'm concluding the policy almost always picks the right action and fails.

