I'm settling on an energy-pumping policy: push right when velocity is non-negative and left otherwise, which should get the car up the hill within about 120 steps. I'm still unsure how to handle the case where velocity is exactly zero at the start.

I'm now planning to hard-wire the network rather than train it: one hidden unit will compute the sign of velocity, and a second layer will amplify it so the output logits follow that sign. The main worry is that when velocity is very small, the scaled signal could be swamped by the contributions from other units, so I'm considering zeroing out the other weights in that path.

I'm going to zero out the other weights in the second layer's column 0 so the sign signal isn't drowned out, and then replace the output weights so the logits follow that one unit's sign: push right when it's positive, left when negative.

I'm working out the weights for the sign path: setting the bias of the second unit to zero, and planning to make the gain large enough that the tiny velocities near zero still produce a clear signal.

I'm checking whether the velocity-based push policy holds up from every starting point, and it should finish in roughly 100 to 120 steps. The current diagnosis is that the output bias favors the right push, so the network ends up pushing right regardless of velocity and the car never builds up energy.

I'm now writing out the specific weight edits: gating the first hidden unit on velocity with large gains, zeroing the other contributions into the second layer's first column, and setting the output weights so the logits flip with that sign.

