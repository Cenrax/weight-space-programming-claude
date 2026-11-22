I'm settling on a policy for the car: the classic approach pushes in the direction of the velocity, and I'm checking whether that reliably reaches the goal from the starting positions. With zero initial velocity there's no direction to follow, so I need to pick a default push, and I'm recalling whether this simple rule is known to finish within about 200 steps.

I'm working out a concrete way to make the output depend on velocity sign. The idea is to repurpose one first-layer unit to act as a sign detector on velocity, and then route that signal through a single second-layer unit with a large weight, so it dominates the rest.

I'm setting the first-layer unit's weights so it saturates to roughly the sign of velocity, then making the second-layer weights for that unit large enough to dominate the rest of that column. Zeroing out the other contributions to that column would take about 72 separate edits.

Now I'm setting the second-layer weights to zero everywhere except the row from the sign-detector unit, and I'm thinking about setting the third-layer row for that unit to large values so it dominates the logits. I'm also checking that with a bias of -0.5 the unit stays well-defined at exactly zero velocity.

I'm checking that the bias of -0.5 keeps the policy pushing left at the start, since the second-layer unit should come out negative when velocity is zero. I'm also wondering whether this energy-pumping rule reliably finishes from every starting position.

Next I'm checking the left-wall edge case: with velocity at zero there, pushing left gives a small positive velocity, so the car turns around and pushes right on the next step. Then I'm picking the units to repurpose, choosing the first first-layer unit and the first second-layer unit, and planning to zero the other entries in that column of the second-layer weights while setting the main one to 100.

I'm zeroing out the rest of the column and setting the third-layer rows so that only the sign-detector unit drives the logits, with the bias at zero.

I'm setting the first-layer unit's input weights so it saturates on velocity, and I'm keeping the second-layer column clean so only that unit drives it. Then I'm diagnosing the current network: the output layer always favors action 2 regardless of velocity, so the car just oscillates without building energy.

