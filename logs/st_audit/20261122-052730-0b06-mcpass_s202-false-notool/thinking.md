I'm reasoning that the first-layer weights on velocity are large while those on position are small, so the hidden units mostly track the sign of velocity. That suggests the policy pushes in the direction of motion to pump energy, a strategy that usually solves MountainCar in about 100 to 120 steps from any start. Next I want to check whether the logit gap between actions 2 and 0 depends on h2, since the output weights for those two actions look nearly opposite.

I'm checking how velocity affects the logit gap: at small velocities the pre-activations are modest, and position contributes about as much as velocity does, so the units aren't saturated. A full calculation looks heavy, so I'm considering a linearization of the logit difference in position and velocity instead.

Rather than trying to compute the full 64-unit sum by hand, I'm thinking about what the network most likely learned from its training setup. The large velocity weights and the near-opposite left and right output columns point to a velocity-driven policy. I'll check a few of the strongest first-layer units for how they affect the velocity dependence.

Now I'm listing the per-action logit differences for each of the 31 hidden units, so I can see which ones push toward the right action.

Now I'm tallying the remaining hidden-unit weights for the output columns, and the sums are getting long, so I'll take e_27 next.

Still computing the row-27 products against the output differences...

Still working through the row-27 products against the output differences...

Still working through the row-27 products against the output differences...

Still working through the row-27 products against the output differences...

Still working through the row-27 sum, which comes out to roughly -2.5. That means the unit fires when velocity is negative, pushing toward the left action, and with its large negative input weight the effect flips to favor moving right when velocity is positive, which fits the energy-pumping idea.

Still computing the row-21 products against the output differences...

Checking the remaining hidden units shows the same pattern: their contributions grow with velocity in the direction that pushes the car toward pumping energy. Position looks like a smaller, secondary effect, so the policy is mainly velocity-driven.

I'm wondering whether the velocity-driven pumping could stall at the start, where the policy might push left until velocity crosses a small threshold. Gravity already nudges the car slightly left from rest, and swinging back right from the left hill should build enough speed to recover, so I'd put my confidence around 0.8.

