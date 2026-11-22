I'm going with the energy-pumping idea, pushing in the direction of velocity, which should get the car up the hill from most starts within roughly 100 to 120 steps. The open question is what to do when velocity is exactly zero, so I'm weighing whether to push left or right at the start, using the starting position near -0.5 as the case to check.

I'm weighing a hidden-layer wiring that pins the output to the velocity sign, which means rewriting all 64 rows of W3 so only row 0 carries signal and the rest are zeroed out.

Setting the hidden weights so the velocity at exactly zero is handled cleanly, with the first hidden unit tied to a scaled velocity and the second layer's column wired to match.

Checking the velocity sign at exactly zero, a left push is a fine tie-break here, since gravity at -0.5 or -0.4 pulls left anyway. Float precision near zero also holds up: a tiny velocity gets amplified enough that the logits still pick the correct side.

I'm checking whether the velocity-sign policy reliably reaches the goal within 200 steps, and I'm fairly confident it does. I'll also zero out the first hidden bias and the related weights so that the initial tie at zero velocity is handled cleanly.

Next I'm going to check why the network ignores velocity: the output weights are nearly antisymmetric, and the bias difference is small, so the hidden units barely respond to the velocity input. That explains the oscillation, so I'll need to rewrite all 64 rows of W3.

