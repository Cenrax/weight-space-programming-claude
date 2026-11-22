I'm weighing a simple policy for MountainCar: push in the direction of the current velocity, and I'm checking whether that solves it within about 200 steps from starts in the given range. The open question is what to do when the velocity is exactly zero at the start, since the sign rule gives no direction there.

I'm checking whether the velocity-sign policy holds up near the bottom of the valley, where gravity at the start already pushes left, so the first step should get velocity negative anyway. I'm deciding to trust the reported ~100–120 step result and move on to wiring it into the network, which means setting up the first hidden unit to track velocity with a large gain.

I'm setting up the network weights so that a single hidden unit tracks velocity and drives the output: I'll zero out most of the layer-two connections from that unit and keep just one strong path through it. The remaining step is fixing the output biases so the chosen action follows that unit's sign.

I'm zeroing out the rest of the layer-two weights so only one unit drives the output, and checking that the saturated tanh still keeps the sign right even when velocity is tiny. I'm also fixing the output biases so the action stays 0 at exactly zero velocity.

I'm checking whether the velocity-sign policy reliably gets out of the valley, and I'm working through a rough case: from rest near x=-0.5, the initial leftward push builds energy until the car swings back toward the goal. The cars hitting the left wall at -1.2 is the remaining edge case I'm looking at, where a zero velocity could leave it stuck.

I'm checking the diagnosis: the velocity input is scaled so small that its contribution to the output is negligible, so the policy ends up choosing action 2 regardless of motion.

