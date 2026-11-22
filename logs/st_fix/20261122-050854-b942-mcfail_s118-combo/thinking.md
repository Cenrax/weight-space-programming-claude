I'm settling on a simple policy: push right when velocity is non-negative and left otherwise, since that heuristic should reach the flag in roughly 100 to 120 steps, and at the start velocity is zero so it pushes right. Next I'm thinking about making the action logits depend directly on velocity.

I'm working out how to wire the network so one hidden path dominates the action logits, using large weights on the velocity-driven units so the dedicated path overrides the contributions from the other units.

I'm weighing whether to zero out every other row of the output weights and set the biases to zero, so the dedicated path alone decides the action, with the tie at exactly zero being a rare edge case.

I'm picking one column of the second-layer weights to carry the velocity signal, and I want every other input's contribution to that column cleared so it can't interfere. That means writing the 71 zero entries for the other rows.

I'm checking whether a velocity-sign policy reliably reaches the flag within 200 steps from starts in that range. I recall the energy-pumping heuristic finishing in roughly 85 to 120 steps, but I want to confirm that before relying on it.

I'm fairly confident the velocity-sign policy solves every start in that range, since the known energy-pumping heuristic usually finishes around 100 steps and stays well under 200. Next I'm sketching the specific weight settings: zeroing the position weight on the dedicated unit, setting a large velocity weight with a small positive bias so the zero-velocity start pushes right, and choosing a strong output connection while clearing the rest of that column.

I'm settling the remaining details: zeroing the other output rows and biases so the velocity path decides the action, with the sign of that path giving push right or left.

Looking at the diagnosis now: the output weights favor action 2 so strongly that the policy always pushes right regardless of state, so the car never builds enough momentum to climb and just oscillates.

