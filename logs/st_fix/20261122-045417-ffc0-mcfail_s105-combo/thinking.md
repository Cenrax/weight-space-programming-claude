I'm settling on a bang-bang rule: push right when velocity is non-negative, left otherwise, which should reach the goal in roughly 100 to 120 steps. I'm also checking whether it holds from every start between -0.6 and -0.4 within 200 steps.

I'm going to make the hidden unit's sign drive the action, setting a small positive bias so that exactly zero velocity still tips toward pushing right. That means editing a few first-layer weights and biases, then zeroing the other inputs into the matching second-layer unit, which comes to about 71 individual edits.

I'm weighing a different route: zeroing the other hidden units' contributions and boosting the weight on the first unit so it dominates. I'm checking whether a large first-layer weight with zero bias would saturate the unit cleanly at velocity zero, since the small positive bias I had might not be enough.

Still working through the weight values: I'm checking whether a large first-layer weight with a modest bias saturates the unit cleanly at zero velocity, and whether zeroing the other second-layer contributions is less work than zeroing the third-layer rows.

I'm picking a large first-layer weight with a 0.5 bias so the hidden unit saturates, then scaling up the second-layer and output weights so this unit decides the action. The other contributions should be too small to flip the sign, so the zero-crossing only sits near zero velocity.

Checking the end of the policy: the hidden unit's bias and the output weights should push the logits so right wins even when velocity is exactly zero. The bias tanh(0.5) plus the large second-layer scale keeps the sign stable, so the start is safe.

I'm checking the remaining part of the earlier analysis: the hidden-layer contributions are too small to matter, so the policy just pushes right all the time and never builds up momentum.

