I'm going to hand-build a controller inside the network, with hidden units set up to follow the gymnasium heuristic, since the learned policy just hovers.

Still working through the controller logic, sorting out how to turn the hover and angle comparisons into something the network can compute.

I'm trying to get abs(x) out of the tanh units, which is awkward since tanh alone doesn't give a clean absolute value. One option is to sum shifted step-like pieces across a few thresholds to approximate it over the observation range.

I'm weighing whether to drop the abs term, since without it the craft could descend too quickly off-center and miss the pad. I'll keep it and approximate abs(x) with a handful of shifted sigmoid steps, since that's cheap given the unit budget.

Next I'm considering a simpler way to make the decision: instead of a strict gate, each action gets a logit that's linear in the comparison quantities, so the argmax lands on main engine only when the hover term beats the angle term and clears the threshold.

I'm checking that the logits work out to the heuristic: with logit1 = A − 0.05, logit3 = −A − 0.05, and logit2 = H − 0.05, the argmax picks main engine only when H beats |A| and clears the threshold. Since everything is linear in A and H, I just need the tanh units to stay in their near-linear range, so I'll keep the weights small and scale the outputs back up.

I'm settling the leg-contact case: when the legs touch, the angle term drops to zero and the hover term becomes a simple function of vertical speed, so the same logit structure can handle landed states.

Treating the legs-in-contact case as its own branch: I'd suppress the side logits there and compare only the hover term against zero, using the ground-level position and vertical speed.

I'm settling how to keep the side engines quiet while the legs are in contact, so the lander doesn't stay awake on the ground, and I'm thinking about a gating unit driven by the leg-contact inputs.

Next I'm checking the leg-contact branch: a gating unit fed by both leg sensors should saturate near one when either leg touches, which can switch off the side-engine logits on the ground. The trickier part is the main-engine logit, since the hover term still pushes it on touchdown and could bounce the lander, so I'm considering a partial leg term to make it require a stronger descent.

I'm checking whether the heuristic actually settles once the lander is on the ground, since a sleeping body would mean the side-engine suppression is enough. Gymnasium's heuristic usually lands within a few hundred steps and then stops firing, so a do-nothing state on the ground should be fine.

I'm estimating where the lander's center sits at rest by adding the leg offsets, since the legs extend below the body and are angled, so the y reference is slightly above the ground.

I'm checking the resting height of the lander: the legs and their angle put the body center a little above the pad, so y sits near zero. The catch is that with |x| around 0.2 the hover term would cross 0.05 even on the ground and keep firing the main engine, so I need to gate that term off once the legs touch.

I'm weighing whether to gate the heuristic's position term with a constant penalty when the legs touch, since a pure hover term would keep firing the main engine on the ground. A small constant subtracted from the main logit on contact should keep the lander settled, though a light one-leg touch is still an open question.

Now I'm settling the numbers for the angle and height terms: the angle target gets a soft clip, and I'm writing the combined angle and hover expressions with their scaling.

Next I'm working out how to set the third-layer weights: most of them will be zero, with only the rows for the hidden units I actually use carrying values. For the second-layer units I'm repurposing, I also need to wire their inputs so they only read from the first-layer units I've built.

I'm working out how to zero out the unused layer-1 inputs to the layer-2 units I'm repurposing, since editing whole rows of W2 would be too much. Setting per-element entries for just the columns I need looks like the more practical route.

Setting the first-layer weights so unused units output zero, then zeroing the second-layer biases and the rows I'm not using, before wiring the third layer.

Now I'm wiring up the weights for the third layer and zeroing out what I don't need.

I'm working out an even approximation of |x| from pairs of tanh units mirrored around a bias, since the difference of their sum gives a curvature term that grows with x squared.

I'm weighing a simpler even approximation for |x|: a pair of mirrored tanh units whose combined output tracks the square of x near zero, with a step-sum alternative if that turns out too coarse.

Checking the even approximation at x = 0, where the two mirrored tanh terms cancel against the 2·tanh(1) offset.

Checking the even approximation at a few sample points, the values climb from zero at x = 0 to about 1.29 by x = 0.8, so the curve looks roughly quadratic near the origin.

I'm checking how the target |x| shape compares to a straight line: the curve is quadratic near zero and flattens out past 0.6. Scaling it down by about 1/1.6 gives values close to |x| across the range, and the slight underestimate near the center is acceptable since it just means a slightly faster descent close to the pad.

I'm checking the step-sum idea against a b=0.5, k=4 pair of tanh units, and the values come out near 0.108 at x=0.1, so the curve still tracks |x| reasonably close to the pad.

I'm checking the step-sum version at b=0.5, k=4: the scaled values come out near 0.057 at x=0.1 and 0.186 at x=0.2, so the curve still tracks |x| reasonably close to the pad.

Now I'm comparing two pairs of tanh units at different scales and averaging them to get a better even approximation of |x|, checking the values at x = 0.1 through 0.4.

Now I'm working out the scaling for the whole pipeline, since the layer-1 units are nearly linear for small inputs and their tanh is close to the identity there.

Setting up the first-layer units now: one linear unit for the angle-and-angular-velocity part of the heuristic, a saturating tanh unit for the horizontal term, and a linear unit for the height and vertical-velocity term, with a small scale so the tanh stays close to linear.

Setting up the abs pair now: two mirrored tanh units with bias -1, whose sum plus a constant gives the even curve I've been tuning. Then the leg-contact unit, which saturates to 1 once both legs touch.

Still working out the layer-2 weights for the height and angle units, since each needs its inputs routed from the right first-layer units.

Now I'm setting the layer-2 pass-throughs: the leg-contact unit just carries its saturated value forward, and the logits come out as linear combinations of the layer-2 units, with the main-engine logit pushed down when contact is made.

Checking whether the leg suppression is strong enough: the main-engine logit drops by about 9.6 once contact is detected, but if the abs-value signal is large enough, the hover term could still outweigh that penalty.

Checking whether the leg suppression is strong enough here: I'm settling on a larger penalty for the main-engine logit on contact, so the hover term can't outweigh it.

Now I'm checking the leg-contact suppression and the main-engine threshold, and confirming the offset in the height term cancels out the constant from the abs pair.

Checking the second-layer weights for the height unit now: the abs-pair contributions get a small coefficient, the hover term is offset by a constant to cancel the bias, and the result is scaled to keep the tanh near-linear. Next I'm working through the first-layer unit that carries the angle term.

Still setting the first-layer weights for the controller: the U0 unit gets small coefficients on angle and angular velocity, and the abs pair U3 and U4 each get slope 2.5 with bias -1.

Now I'm double-checking the sign convention against the gymnasium heuristic, since the target angle is built from the horizontal position and the angle term.

Now I'm checking the controller's main-engine rule against the heuristic's thresholds, and the next line is the contact override that cuts the hover term down to just reducing fall speed.

Now I'm checking the sign convention: positive angle tilts the tip so the main thrust pushes left, which means x > 0 calls for a leftward push. I'm laying out the weight edits next, with units U0 through U5 each getting only the columns they use.

Still filling in the weight matrices: the third layer's first rows are set, and the rest stay zero because their inputs are all zero.

Now I'm checking the output weights against the 0.05 thresholds: the pre-activation for the hover logit is already shifted by the bias, so it should sit right near the switch point at A ≈ 0.05.

Now I'm sanity-checking a sample trace state, with the soft-clipped angle term computed at that point.

Now I'm sanity-checking the controller on a sample state: the tilt term comes out near 0.36 and the abs-value term near 0.31, which puts the hover logit negative, so it fires the left orientation engine to rotate the lander counterclockwise, matching what the heuristic does.

I'm noting that the policy's main-engine logit carries a positive bias, and that action 0 never gets picked at all, so the network can only fire the main engine or the side engines and ends up hovering near the same height.

Now I'm filling in the first-layer weights row by row: the angle and angular-velocity rows go into the tilt unit, the abs pair gets its slopes and biases, and the leg rows feed the contact unit.

Still filling in the second-layer weights: I'm setting the first rows for the first-layer units, and the remaining entries stay at the values already chosen.

Still filling in the first-layer weight matrix: I'm zeroing out the old entries in the controller rows and putting in the specific coefficients for the tilt and abs units.

Still filling in the first-layer weight matrix: I'm writing out the rows for the angle, height, and leg inputs, then setting the bias and the second-layer entries.

Now I'm writing out the weight matrices: zeroing the first-layer rows except for the columns the controller uses, then setting the second- and third-layer entries.

