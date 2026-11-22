I'm planning a velocity-based policy for MountainCar, pushing in the direction of the current velocity, and I'm checking whether it handles the case where velocity is exactly zero at the start.

I'm now working out how to change the network so its output depends only on velocity, by setting one hidden unit to a scaled velocity and wiring it through the second layer, though zeroing the many other weights into that unit would take a lot of edits.

I'm weighing whether to zero out the other incoming weights to that second-layer unit, or just make its weight large enough to dominate. Dominating is less work but can flip the sign for very small velocities near the turning points, so zeroing the column is cleaner, and the exact-zero start is the only case where I'd need care.

I'm deciding to zero the other incoming weights into that second-layer unit, since that's 71 edits, and I'm considering whether I can instead neutralize the other first-layer units by setting their weights to zero so they contribute only a constant.

Now I'm setting the second-layer bias to zero and its weight from the first unit to 10, then building the output layer so that only the first second-layer unit feeds it, with logits of -10, 0, and 10 on its row. At zero velocity both hidden activations vanish, so the policy ties toward the left action, and I'm considering whether a slightly negative bias on the no-op logit would keep it from ever being chosen.

Rather than zeroing all 71 rows of the third layer, I'm considering a shortcut: scale the dominant row so its signal outweighs the other units' combined contribution, though that leaves a small ambiguous zone near zero velocity. Zeroing every row is cleaner, so I'll write out those 71 rows.

Since the gap-of-information case is settled, I'm now checking whether the velocity-sign rule holds from all starts, which I believe it does at roughly 85 to 125 steps. Next I'll write the edit block, starting with the 71 zeroed rows in the third layer.

