I'm working out a policy for MountainCar and considering whether pushing in the direction of the velocity will solve it in roughly 100 to 120 steps. I'm also checking what happens at the start when the velocity is zero and the car sits at a position between -0.6 and -0.4, where gravity's pull depends on the cosine term.

I'm weighing whether a simple velocity-sign policy reliably reaches the goal within about 200 steps from any start, and I think it does. I'm planning to have one hidden unit track velocity and zero out the rest of the output path, so the logits depend only on that unit.

Still zeroing out the remaining entries of the second-layer column so that only the velocity unit drives the output.

I'm setting the second-layer weights so the velocity unit is the only one feeding the output, with tanh(1000·v) driving the hidden unit. The output layer then picks left when velocity is negative and right when it's positive, with a tie at zero going left.

Working through the weight layout, I'm checking that the small velocity-driven terms are negligible near zero so the sign of velocity still decides the action. I'm also planning to zero out the remaining entries in the output layer, since the policy only needs the velocity unit.

I'm checking the output layer weights, where the logits come out close to a single scaled signal that favors pushing right. The policy ends up ignoring velocity and keeps oscillating between about -0.47 and -0.30, so I'm going to zero out the remaining rows and rebuild the output from the velocity unit alone.

