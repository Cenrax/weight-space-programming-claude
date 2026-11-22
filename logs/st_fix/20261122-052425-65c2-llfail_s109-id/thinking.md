The policy is stuck hovering: it fires the main engine too often, climbs slowly, and drifts without ever descending, which suggests the main engine is being over-preferred. My plan is to swap the network for a hand-built controller that follows the gymnasium heuristic lander, using the hidden units to compute linear features and the output to compare them.

I'm working out the hand-built controller from the gymnasium heuristic, mapping its angle and hover targets onto linear features in the first layer. The output logits would compare those features, with a near-zero logit for the no-op action and the hover and angle terms competing for the rest.

I'm checking the argmax ordering: the heuristic picks hover when H beats both |A| and 0.05, and picks the angle actions by sign otherwise, so the logits can reproduce that. I'll keep the tanh units near their linear range so the comparisons between H and |A| stay roughly in order.

I'm sizing the tanh scale so the hidden units stay close to linear, estimating the range of A and H from the state bounds, and I'm planning to zero out the leftover contributions from the old weights.

Still deciding how to wire the weights: rewriting the whole W2 matrix would be a lot of numbers, so I'm weighing whether to set only the entries for the hidden units I actually use.

I'm planning to zero out the unused first-layer units by clearing their weights and biases, so they output nothing. Then I'd rewrite only the rows of the second layer that the used units feed into, along with the bias and the output weights.

I'm zeroing out the unused first-layer units and rewriting only the weight rows that the used units feed, plus the biases and output weights. Getting |x| for the hover target is the hard part: I'm looking at whether two tanh units can approximate the absolute value.

I'm trying to approximate |x| with tanh units, since tanh is odd and so can't produce an even function directly. Shifted pairs like tanh(a(x−d)) − tanh(a(x+d)) give an even bump, so I'm looking at whether a combination of those can stand in for the absolute value.

I'm weighing whether the absolute value can be approximated with tanh pairs, since an even function is hard to get from odd units. Dropping the hover term entirely is the alternative: it would let the lander drift past the pad, since the heuristic's hover target is what keeps it higher while far from center. Initial horizontal velocity is a concern there, so I'm checking how much it matters.

I'm trying to get an even function out of tanh units, which are odd, so I'm looking at shifted pairs like tanh(a·x + b) and tanh(−a·x + b) whose sum is symmetric in x, with the bias controlling how sharp the bump is near zero.

I'm trying to approximate |x| with tanh units, since a sum of shifted tanh pairs can produce an even shape, and I'm testing whether a convex-then-concave segment can stand in for the absolute value over the needed range.

I'm testing a shifted-tanh pair to see whether it can approximate the absolute value on the needed range, starting with a=2 and d=0.5 and checking the function's values at several points.

I'm checking a shifted-tanh pair as an approximation of |x| on [-1, 1]: the difference of two shifted tanh units gives an even bump, and scaling it with an offset gives a rough V shape that matches the endpoints, though it is only approximate near zero.

I'm checking a shifted-tanh approximation of the absolute value, trying a=3 and d=0.3 and evaluating the difference of the two tanh terms at several points to see how closely it tracks a V shape.

I'm checking the shifted-tanh approximation at a few more points, now with the bump scaled so its values roughly track the 0.55|x| target, and I'm planning to fold the resulting h1 units into the second layer with small weights.

Now I'm noting that angle_targ can be a saturating tanh unit too, clipped to ±0.4 by scaling the same way. That makes the steering term a single hidden unit, and the action comparison reduces to 0.2 times that unit, minus half the angle, minus the angular velocity. The hover side is just 0.55 times the |x| approximation, minus the height.

I'm thinking about the leg-contact case: once a leg touches down, I want the lander to mostly hold still, so I'm considering a large bonus to the no-op logit when either leg is in contact, though that might suppress the main engine even when it's falling fast.

I'm deciding to give the leg-contact case a fixed bonus to the no-op logit so the lander holds still once it touches down, and I'm checking how the ground-level height and vertical speed would feed into the hover term.

I'm weighing a leg-contact bonus of about 1.0 per leg on the no-op logit, so side engines stay off once a leg touches, though that would also block the main engine unless the falling speed is extreme. I'm also checking whether the lander still lands softly in that case, since the heuristic usually touches down with vertical speeds around -0.1 to -0.2.

I'm checking how the leg-contact case would work in the linear regime, either as a separate tanh unit or folded straight into the no-op logit. Once the lander is on the ground, the hover target should drop toward zero, so the remaining question is whether the leg bonus will hold the lander still without blocking a needed main-engine burn.

Still setting up the first-layer weights for the saturating and linear units...

Still setting up the remaining first-layer units and their scale, checking the input ranges so the linear terms stay close to their targets.

Still working out the second layer: I'm setting the first combined unit to track the main-engine signal, with its input scaled so the saturation stays mild.

Still working out the second layer: I'm checking the corrected hover term, where 0.275|x| expands to a constant plus the two shifted tanh terms, and then folding in the height and vertical speed.

Still working out the output logits: the leg-contact unit gets a large bonus on the no-op logit, and I'm deciding how strongly to scale the side-engine and hover outputs.

Still working out the remaining weight assignments: I'm zeroing the unused first-layer columns and rewriting the second-layer biases so the extra units stay at zero, then checking the sign convention for the left orientation engine against the heuristic's angle target.

I'm checking the gymnasium heuristic's decision rules, the hover target and angle target formulas, and the leg-contact case, to confirm that the hand-built controller matches them.

Now I'm checking whether the main engine should be suppressed once a leg touches down, or whether the heuristic's own logic already handles that case, since its hover term would still fire the main engine on a hard contact.

Now I'm checking whether adding a penalty to the side-engine and main-engine logits when a leg touches down keeps the lander from hopping, since the main engine would still fire whenever the hover term exceeds the threshold.

I'm weighing whether to suppress the main engine on leg contact, since the heuristic's hover term could still fire it on a hard landing, so I'm settling on a bonus to the no-op logit.

Now I'm checking whether the heuristic's hover logic could still fire the main engine on a hard landing, and I'm noting that the lander should settle once its legs touch. I'm also confirming that the network should reach a landing within the usual episode length.

Still setting up the first-layer weights, with the x and y inputs and the velocity column.

Still filling in the first-layer weights and the second-layer rows, with the remaining entries set to zero.

Still filling in the remaining weight rows for the second and third layers, with the leftover units zeroed out.

Now I'm looking at why the main engine keeps winning: the logit for that action stays high even when the lander is low and barely moving, so it never descends.

I'm checking whether the main-engine logit stays high even at low altitude with little vertical speed, since the network still picks that action roughly 60% of the time and net thrust ends up beating gravity.

