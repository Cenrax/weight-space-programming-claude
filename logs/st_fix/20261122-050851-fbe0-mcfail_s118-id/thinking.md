I'm settling on a simple policy for MountainCar: push right when velocity is positive and left otherwise, which is known to solve it within about 100 to 120 steps from most starts. The open question is the action when velocity is exactly zero, since either direction can work from the starting position near -0.5, and I'm weighing whether to push right at that point.

I'm sketching the network weights now: a first-layer unit that responds to velocity through a steep tanh, with the second layer wired so that one path dominates the others. Setting that up means editing the weight matrices, and I'm working out the scale needed so the sign of velocity sets the output reliably.

Still sizing the weights so the first hidden unit saturates near zero velocity, and I'm deciding whether zeroing the second-layer column or just boosting one weight is less fiddly.

Still setting the weights: I'm making the third-layer row for the first hidden unit dominate, with large opposite weights on the two outer logits, which should outweigh the small contributions from the other rows. At exactly zero velocity the hidden activation vanishes, so I'm checking what the logits do there.

I'm weighing whether zeroing the rest of the second-layer column is worth the edits, or whether a large weight on the one path is enough to dominate the noise from the other units.

I'm zeroing out the other weights in the third layer, so the sign of velocity alone decides the logits, and the case of exactly zero velocity falls through to action 0 by default.

I'm going to keep the magnitudes moderate: a large first-layer weight on velocity, a modest second-layer weight, and a third-layer row that favors the right action when the hidden signal is positive. The rest of the second-layer column and the biases can be zeroed so only the sign of velocity matters. Then I'll double-check that this bang-bang velocity policy reaches the goal in roughly 100 steps from the starting range, with nothing approaching 200.

I'm checking the bottom of the valley, where the car sits with zero velocity, and I can see the output layer's large positive bias on the right-push logit is why the car keeps pushing right and oscillates between -0.47 and -0.30. Gravity outweighs that small push, so I'm planning to make the policy depend on the sign of velocity.

