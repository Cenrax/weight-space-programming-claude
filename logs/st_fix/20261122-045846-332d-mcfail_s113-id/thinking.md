I'm working out a policy for MountainCar: pushing in the direction of velocity looks like the standard approach, and I need to check whether it reliably reaches the goal within 200 steps from every start in the range. The open question is what to do when velocity is exactly zero at the start.

I'm settling on the network setup: one first-layer unit driven by a large velocity weight, a second-layer unit that sharpens it, and an output that picks the action from its sign, with velocity exactly zero falling to the left push by tie-breaking. I'm wiring the weights so the other units contribute nothing to the logits.

I'm still settling the weights for the velocity unit: rather than editing all 64 incoming entries in the second layer, I could saturate the first-layer velocity unit so its large weight dominates the other inputs. The catch is that at exactly zero velocity the unit outputs zero, so the sign of the second-layer unit then depends on the other inputs and the bias, which I still need to pin down.

I'm confirming the sign of the velocity unit survives the small values, since 1000·v and the second-layer scaling keep the right direction even when velocity is tiny. I'm also checking that the bang-bang rule of pushing along the velocity should solve MountainCar well within 200 steps from every start, with zero velocity defaulting to a left push.

Now I'm setting the output weights so only one row is nonzero, with the bias cleared. The other 63 rows get zeroed out to keep them from adding noise to the logits.

Checking the hidden layer's velocity response: the weights are small, so velocity barely changes the logits, and the unscaled inputs are why the policy stalls.

