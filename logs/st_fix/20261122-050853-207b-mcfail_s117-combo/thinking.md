I'm settling on a simple energy-pumping rule: push right when velocity is positive and left otherwise, which typically gets the car up the hill within about 120 steps. At the start, velocity is zero, so I'll just pick left, since gravity takes over from there.

Next I'm deciding how to wire the network so the velocity signal dominates the output logits. The simplest route seems to be a single strong hidden unit driven by velocity, which would then push hard on the left and right action logits, though the other units' contributions would need to be outweighed.

I'm weighing whether a very sharp velocity-driven hidden unit, scaled up with a large first-layer weight, would dominate the other units' contributions, though near v=0 the sign could get noisy. At exactly zero velocity the output would be arbitrary, but either direction still lets the car pump its way up the hill.

Still setting the weights so the velocity unit dominates the output logits...

I'm checking whether the velocity-sign policy reliably reaches the goal within 200 steps; from what I recall it typically finishes in roughly 85 to 125 steps from starts near -0.5. Since gravity's pull is near zero at the bottom, whichever action I pick at v=0 just sets the initial velocity, so that choice doesn't matter much.

I'm checking whether the network still behaves as intended near zero velocity, since the sign there could flip. I'm also noting that the output layer's bias favors action 2, which might make the policy lean toward constant pushing rather than tracking velocity.

I'm noticing the velocity weights are so small that the hidden activations barely track velocity, so the policy effectively pushes right all the time and the car just oscillates without climbing.

