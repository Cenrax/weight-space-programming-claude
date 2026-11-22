I'm settling on a simple energy-pumping rule: push right when velocity is positive and left otherwise, which I recall solving MountainCar in roughly 100 to 120 steps. The open question is the zero-velocity start, since picking the left push there sends the car swinging back first, and I'm not yet sure that reliably finishes within 200 steps from every starting position.

I'm planning to set the first hidden unit to fire on velocity sign with a large weight, then route that signal through the second layer and the output so the policy depends only on that unit. Rather than zeroing out a whole column of weights, I'm considering zeroing the output rows except one and making that row's second-layer input dominated by a single strong connection, though the other incoming terms could still add up enough to disturb it.

Writing the first-layer weights to zero out the other hidden units, so the network reduces to a single velocity-driven channel...

I'm checking whether starting left at zero velocity still works, since the velocity-sign rule ties there and falls to action 0, and I'm wondering if the car can swing out of the valley from that start.

I'm settling the bias for the noop action at -1 so it never wins, which leaves ties at v=0 resolving to the left push. I also checked that with float32 velocities near 1e-6, the scaled tanh still keeps the correct sign, so the policy direction holds. Next I'm running a quick dynamics check from a start near -0.5 with a left push.

I'm checking the dynamics from the bottom, where the car should take a couple of swings to get out. I'm fairly sure the velocity-sign policy averages around -115 steps and succeeds every time. Next I'm working out why the network ignores velocity: its small first-layer weights mean the velocity signal is almost invisible, so the output ends up depending only on position and always favors action 2.

I'm zeroing the first-layer row and bias for the other hidden units and setting the velocity unit's row to a large weight, then doing the same for the second layer so only one channel carries the signal.

