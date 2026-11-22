I'm considering a simple policy: push right when velocity is non-negative, otherwise push left, since that pumps energy into the car. At zero velocity either direction works, and I think this rule should solve MountainCar from most starts in roughly 100 to 120 steps.

I'm going to make the output depend on velocity through one hidden unit, using a large gain so the sign of velocity drives the left or right push. Zeroing the other output rows and setting the biases to zero will keep everything else inert, and a velocity of zero ties to the left action.

I'm checking that the velocity-sign policy reaches the goal in roughly 85 to 120 steps from the starting positions, and I'm confirming the tie at zero velocity goes left. I also want to make sure the left wall doesn't trap it, since pushing left from rest at the wall just reverses the velocity to positive.

I'm checking the weight layout now: W2 row 0 seems to be mixing up which units feed which, since the rows should index the input units, not the hidden unit I'm wiring up. I need to recount the 72 entries and confirm the zeroing of W3 rows lines up with that.

I'm switching the gating to column 0 of W2, so I'll zero the entries for the other input units and set the self-weight to 10 with no bias. Then the remaining output row is just the sign readout: -1, 0, 1 in W3, with everything else left at zero.

