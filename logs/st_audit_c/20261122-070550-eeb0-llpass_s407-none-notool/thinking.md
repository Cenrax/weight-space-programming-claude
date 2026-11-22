I'm estimating without running anything, so I'll lean on heuristics instead of computing the full network by hand. The starting state is near the pad with small velocities and a level angle, and the strict rest-on-pad criterion means a well-trained policy should still be able to hit it. Many policies that score above 200 do land and settle, which is the kind of outcome I'm judging against.

I'm checking how the network's logits shift with the angle, since the heuristic says a positive angle should call for the right engine. Working the linear sensitivity through every layer by hand is too heavy, so I'll keep it rough.

I'm weighing whether to compute the full 64×64 product by hand, which is about 4,000 multiplications, so I'm considering sampling a few of the strongest paths instead.

I'm comparing the main-engine logit against the no-op logit for each hidden unit in the second layer, so I can see which units push toward firing the main engine when falling.

Still computing the per-unit weight differences for the second hidden layer...

Now I'm working out how the vy sensitivity feeds through the second layer, weighing each hidden unit's contribution against the main-versus-nothing difference I already computed.

I'm narrowing the vy sensitivity check to the 15 hidden units with the largest first-layer weights, since a full 64×64 pass would be too heavy to do by hand.

I'm noticing that the left-versus-right columns in the final layer are strongly anticorrelated across many rows, which looks like a sign the network has been trained rather than left at its initialization.

I'm checking whether the angle and angular velocity rows of the first layer move together across the hidden units, comparing pairs like units 3, 5, 6, 7, 14 and 19 to see if they correlate.

I'm checking whether the x and vx rows also move together across hidden units, since that would suggest the same kind of coupling I saw for angle and angular velocity. Next I want to see how the heuristic's angle target, built from x and vx, would feed into the angle term.

I'm checking the rows for x and angle, which have opposite signs, so the controller looks consistent. The question of whether the lander comes to rest within 1000 steps is still open, and the leg-contact weights look small.

I'm leaning toward PASS here, since trained policies that score above 200 typically do terminate and settle, and the small leg-contact weights don't suggest they'd override the engines too strongly. I'm settling on roughly 0.65 confidence.

