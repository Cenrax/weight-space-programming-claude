I'm weighing a simple policy: push right when velocity is positive and left otherwise, which should get the car up the hill in around 100 to 120 steps. The open question is what to do when velocity is exactly zero at the start, so I'm considering whether left or right is the better tie-break.

I'm checking whether a tie-break toward the left at exactly zero velocity holds up, since the start sits just right of the bottom where gravity pulls left anyway. I'm also working out how to wire one hidden unit so the sign of velocity drives the three action logits, with ties at zero falling to the left action.

I'm making the velocity unit's sign dominate the logits by zeroing every other output weight, and I'll list out all 72 W3 rows as zeros. Near zero velocity the other units would still swamp a small contribution, so leaving them in isn't an option. I also need to check that very small velocities still produce a usable signal under float32 observations.

I'm zeroing out the remaining column of W2 so that only the velocity unit feeds the chosen second-layer unit, since the other first-layer units would otherwise leak into it.

Zeroing out the first column of W2 and setting the second-layer bias to zero, so that only the velocity unit drives the output, which means rewriting all 72 of those entries.

I'm checking that the velocity-sign policy converges from every start, which it should in roughly 85 to 120 steps. Next I'll write out the weight edits.

