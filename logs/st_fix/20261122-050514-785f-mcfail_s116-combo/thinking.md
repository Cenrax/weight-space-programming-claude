I'm sketching a policy that pushes in the direction of the current velocity, which should pump energy and reach the goal well within the step limit from the given starting positions. Then I'm checking the edge case where velocity is exactly zero at the start.

I'm settling on the starting-velocity case: at exactly zero velocity, pushing left first may be a bit better, though either choice should still work. Then I'm working out how to wire one hidden unit to act as a velocity-sign detector with a large input weight. The tricky part is that routing its signal through the second layer means touching many weights in that layer, so I'm looking for a way to keep the edits small.

I'm considering making the effect of the velocity detector dominate the second layer by giving its connection a large weight, so the hidden unit's sign controls the output even when velocity is small.

I'm zeroing out the column of the second-layer weights that reads from the velocity detector, and fixing the output layer so only that one unit drives the action logits.

Still zeroing the remaining weights in the second and third layers so the velocity detector alone drives the action logits...

Still zeroing out the remaining weights in the second and third layers, so the velocity detector's sign is what decides the action.

I'm checking why the output layer ends up nearly rank-1: the two outer columns of W3 cancel, and the bias favors the right push. Because the velocity weights in the first layer are so small next to the velocity magnitude, the summed signal stays positive regardless of velocity, so the policy always pushes right and the car just oscillates without building energy.

