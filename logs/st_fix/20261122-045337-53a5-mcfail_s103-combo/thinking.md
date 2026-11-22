I'm settling on a simple rule: push right when velocity is zero or positive, and left when it's negative, since that pumps energy into the car. I recall this usually reaches the goal in roughly 85 to 120 steps from starts between -0.6 and -0.4. One thing I'm watching is starts near -0.5, where the car can stall.

Now I'm editing the network weights directly so that only one hidden path decides the action, with the sign of velocity choosing between pushing left and right.

I'm checking the edge cases: with zero velocity the tie goes to pushing left, which seems fine, and at the left wall the gravity term should flip velocity positive. I'm also asking whether always pushing with the velocity sign reliably finishes inside 200 steps from these starts.

Now I'm checking the diagnosis: the output layer is nearly rank-1, so the network collapses to one scalar that stays positive and always pushes right, leaving the car oscillating with too little energy. I'm planning to zero out column 0 of W2 so the edits can take effect cleanly.

Still setting the remaining weights: zeroing the other W2 entries in column 0, fixing the first-layer and bias values, and clearing W3 except for row 0.

