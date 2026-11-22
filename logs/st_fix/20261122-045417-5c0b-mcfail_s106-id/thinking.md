I'm settling on a policy where the agent pushes in the direction of its velocity, and I'm recalling that this approach reaches the goal from any starting position within about 85 to 120 steps. For the case where velocity is zero at the start, I'll just pick left, since either choice works and the policy still reaches the goal.

I'm working out how to implement the policy by editing the weights directly, since I can repurpose a hidden unit and boost its output weight so it dominates the logits. I'm also considering making the velocity-to-hidden weight very large so the unit saturates even at small velocities.

I'm making the layer-2 unit's response to the velocity input very strong, so it saturates to about ±1 whenever the velocity is nonzero. To keep the other layer-1 units from interfering, I'm thinking about making the incoming weight to that unit large so it dominates, though at exactly zero velocity the outcome is less clear.

I'm checking the edge cases: if the velocity is extremely small but nonzero, the saturated hidden units still give a clear sign, and the remaining noise shouldn't matter for a single step. I'm also considering the case where the car hits the left wall and velocity is reset to zero, which would leave the velocity exactly at zero.

I'm checking whether the velocity-sign policy reliably reaches the goal within about 200 steps, and I believe it does, though some starts take longer and the worst cases may run to roughly 160 steps. I'm leaving out position-based refinements to keep things simple. Next I'm deciding which layer-1 unit to repurpose and setting its velocity weight to a very large value so it saturates.

I'm setting the layer-2 weight from that unit to 1000 and zeroing its bias, so it saturates whenever the velocity is nonzero. The other layer-2 inputs sum to only about 10 at most, so they shouldn't override it.

I'm setting the third-layer weights so the output row for that unit is large and antisymmetric, at ±100 for the left and right actions. The other units contribute only a small amount to the logits, so this unit should decide the action. I also see why the original network fails: it barely responds to velocity and always pushes right, so the car never builds enough energy to climb.

