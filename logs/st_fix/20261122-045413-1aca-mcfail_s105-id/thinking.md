I'm settling on a velocity-sign policy, pushing in the direction of motion, which should get the car up the hill in around 100 to 120 steps from most starts. The open question is what happens when velocity is exactly zero at the start.

I'm now weighing how to break the tie when velocity is exactly zero, leaning toward pushing right since the car would drift back anyway. Implementing the velocity signal means wiring the first hidden unit to a scaled tanh of velocity, then propagating that through the second layer, which would mean adjusting many individual weights.

I'm zeroing out the other weights in that second layer so the first unit's signal dominates, rather than letting the remaining contributions blur it near zero velocity. I'm also considering zeroing the third layer's other rows so the output depends only on that one unit.

I'm sizing the gains so the first hidden unit saturates on any nonzero velocity, then using a large weight on the second layer and a dominant row in the output to override the other contributions. The remaining question is the exact-zero case, where the first unit outputs zero and the result depends on the second-layer bias and the leftover terms.

I'm setting the first hidden unit's bias so that zero velocity tips it positive, which should make the car push right at the start. I'm checking whether that's a good opening move from around -0.47, since the earlier trace suggests it drifts back afterward and then the velocity-sign pumping takes over.

I'm checking whether pushing in the direction of velocity holds up across all starts, and I'm fairly confident it does. To be safer, I'm considering zeroing out the remaining W3 rows, since their combined contribution is small compared with the dominant row.

Checking the remaining weight edits, I'm confirming that W1[0,0] goes to zero, since its small value is negligible next to the large velocity gain. I'm also noting that the network is outputting action 2 every time, with the output layer pulling toward one direction. That explains the oscillation around -0.47 and -0.30: constant pushing can't overcome gravity, so there's no energy pumping.

