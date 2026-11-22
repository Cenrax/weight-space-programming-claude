I'm working out a simple rule: push right when velocity is positive and left otherwise, since that pumps energy into the car. Starting from rest is the tricky part, so I'm checking how the car behaves when it begins at zero velocity.

I'm wiring up a single hidden unit to respond only to velocity, so it can drive the policy, and I'm weighing whether a large input weight will make it switch sharply near zero. Rewriting every downstream weight would be tedious, so I'm considering scaling one output connection to dominate the rest instead.

I'm zeroing out the rest of that column in W2 so only the first hidden unit feeds the first output, and setting that output's bias to zero with the weight at 10. Then I'll set the last layer's rows so only the first row is active.

I'm settling the starting choice at zero velocity: leaning toward setting the bias so the car goes left first, since swinging left and back should build energy. I'm recalling that the velocity-sign policy reaches the goal in roughly 100 steps, and I'm weighing whether a tie at zero velocity matters.

I'm checking whether the hidden units stay sign-correct at tiny velocities, since float32 still keeps the sign of very small values. For the starting position, I'm weighing whether a left push helps, since gravity already pulls the car toward the bottom from a point right of it.

Settling on a tie-break for the starting velocity: left at v=0 is the default, and I'm making that explicit with a small positive bias on the left output. I'm also wondering whether the other entries in the first row of W2 still need to be set.

I'm noting that the network's output bias makes it always pick action 2, so the car just oscillates without building energy. I'm going to zero out the rest of the column and set W2[0,0] to 10 to make the first hidden unit drive the policy.

