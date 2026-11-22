I'm working out a policy for this, and the classic approach is to push in the direction of the current velocity. That kind of energy-pumping policy usually gets the car out within about 120 steps from starts around -0.6 to -0.4. I'm still weighing what to do when velocity is exactly zero, and whether a tie should go left or right.

I'm settling the network weights by hand: one first-layer unit gets a large gain on velocity so it acts like a sign detector, a second-layer unit copies that signal, and the output weights map the result onto the action. With velocity exactly zero, every logit comes out equal and the tie falls to the left action.

Next I'll lay out the remaining output weights row by row, zeroing them so only one unit drives the action. I'm also checking whether starting at zero velocity with a left tie could send the car into the left wall, and working through the gravity numbers to see that it moves right instead.

I'm checking the bias on the output layer, which leans toward action 2, and the hidden features barely change across the narrow range of raw inputs, so I'm looking at why the logits stay so close together.

I'm noticing the network's output barely depends on velocity, since the raw input weights are too small to move the hidden features much. That leaves the bias favoring action 2, so the car just keeps pushing right and oscillates without climbing.

