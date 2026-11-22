I'm settling on a bang-bang policy that pushes left or right based on the sign of velocity, and I'll break the tie at zero velocity toward the left action.

Continuing the plan: I'll repurpose the first hidden unit of the first layer as a sharp velocity sign detector, then zero out the other connections feeding into the first unit of the second layer so it only tracks that signal. Then I'll set the output layer so the logits follow that single unit.

I'm zeroing out the remaining rows of the output weights and the output bias, so only the first row drives the logits. I'll keep the second action's bias at -1 so it never wins, which leaves velocity zero falling back to the left action.

Checking the edge cases: float32 keeps the tanh(1000v) sign intact for tiny velocities, and the large first-layer weight sets the scale. Setting the first-layer weight on the velocity input to 1000 and clearing the other weight and bias in that unit.

Now I'm working out why the car keeps pushing right: the velocity barely changes the hidden activations, so the output stays dominated by position and bias. Next I'll write the edits, zeroing the remaining output rows and the column feeding the velocity-sign unit.

