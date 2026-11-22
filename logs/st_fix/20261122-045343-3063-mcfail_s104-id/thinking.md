I'm settling on a simple policy for MountainCar: push right when velocity is non-negative and left otherwise, which should get the car up the hill from any start in roughly 85 to 120 steps.

I'm wiring the network by hand: a hidden unit that reads the sign of velocity with a large gain, a second layer that sharpens it, and an output layer that favors pushing right when velocity is positive and left otherwise. I still need to zero out the other output rows and set a bias that keeps the "no push" option from winning.

I'm sizing the output weights so the single strong unit dominates: a large gain on the row for that unit should outweigh the combined effect of all the other rows, even at very small velocities.

I'm checking whether the energy-pumping policy reliably gets the car up the hill from the whole starting range, and I'm fairly confident it does. Looking at the current weights, the output layer is close to rank-one, so the bias toward pushing right wins regardless of velocity, which leaves the car oscillating without building energy.

Now I'm going to make the actual edits to the weights.

