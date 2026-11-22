I'm going to build a working policy by setting the network weights directly, mirroring a known heuristic controller that reliably scores around 200. Its target angle comes from the hull angle and angular velocity, clipped to a small range, and the hover target scales with the absolute horizontal angle.

Still working through the heuristic's switching rules, checking how the hover and angle terms should decide between the four actions.

I'm checking the tie-breaking case where hover is below 0.05 and the heuristic falls back to doing nothing, and confirming the logits [0.05, A, H, -A] reproduce that exactly. Next I'm thinking about clipping the angle target to ±0.4 with a smooth tanh, and how to handle leg contact, where the angle term should vanish, using saturating units in the second layer.

I'm checking whether the leg-contact case matters much, since after touchdown the hover term just tracks a small target near the pad. The angle term could still fire side engines on the ground, which would keep the lander awake and cause jitter.

I'm working out a gating scheme for the leg-contact case: a unit that saturates negative when either leg touches, so the angle term gets suppressed on the ground.

I'm using a pair of units to gate the angle term: one carries the angle signal minus a large penalty when a leg touches, and a second unit subtracts that penalty back out, so the contribution goes to zero on the ground and stays linear in the air.

I'm considering how to handle the leg-contact case for the hover term too: the heuristic zeroes the angle term and sets the hover term to a damping-only value when either leg touches, so I'd gate that the same way using the summed leg signal.

I'm checking whether the hover term needs leg gating at all: with legs down, the heuristic's hover target is close to the pad, so the difference from the airborne value stays small, and I'm leaning toward skipping it.

I'm checking whether the hover term also needs gating: at |x|≈0.2 it can exceed 0.05 on the ground and fire the main engine, so I'll gate it the same way as the angle term.

I'm thinking about how to zero out the unused hidden units, either by clearing their outgoing weights or by setting the used units' input columns to zero, and I'm weighing whether that means hundreds of individual edits or fewer full-row writes.

I'm replacing the first-layer weights for the unused hidden units with zeros, so they output nothing, and then I'll wire only the used units into the second and third layers.

I'm trying to get |x| out of the tanh units, since a single unit can't produce an absolute value. One idea is a pair of tanh units offset by a shift, so their sum approximates a symmetric function of x that I can use for the hover target.

I'm trying to get a soft absolute value out of the tanh units, since a single unit can't produce |x|. One option is a symmetric combination of shifted tanh terms, but the shifts don't give a clean result, so I'm weighing whether a quadratic approximation would serve the hover target well enough.

I'm trying to build a soft absolute value out of tanh terms, since a single unit can't produce |x|. Summing tanh(ax+b) and tanh(-ax+b) gives an even bump that I can flip into something that grows with |x| and saturates, and I'm picking b and a so it roughly matches 0.275|x| over the range I need.

I'm checking how a sum of shifted tanh terms gives an even bump in x that grows with |x| and saturates, and I'm picking the slope and offset so it roughly tracks the absolute value over the range I need.

I'm checking how well the even tanh bump tracks |x|: it rises from zero and saturates, though it underestimates small values, and since it only sets the hover target, that error matters little.

I'm turning the soft-absolute-value idea into two layer-1 units, tanh(1.5x+1) and tanh(-1.5x+1), and I'll feed their sum into the hover target with weight -0.275. Next I'm planning a layer-2 unit that gates the hover term by the leg signal.

I'm settling the first-layer features now: the height and vertical-speed signals go into one combined linear unit, and the angle target is the clipped mix of the hull angle and its rate.

I'm setting the angle target as a tanh unit over 0.5x + vx so it soft-clips to about ±0.4, which folds into the angle term as 0.2 times that unit minus 0.5 angle and the angular velocity. Then I'm adding a second layer-1 unit for the rate-and-angle part, a tanh of the scaled negative of 0.5 angle plus angvel, and I'm weighing whether a smaller scale like 0.5 keeps it close to linear before rescaling it in the next layer.

I'm setting the hover-versus-angle switch in layer two: one unit carries the angle signal, gated by the leg sum, and a partner unit removes the gate's offset. The vertical-speed feature uses a small scale so it stays close to linear.

I'm settling the gating constants for the angle unit: with the leg signal at full strength, a large negative offset pushes the angle term to about -1, so its contribution cancels against the partner unit and the scale stays near 2 with the offset around 8.

I'm settling the logits from the gated units: the angle and hover differences each go through their gate, and the zero-leg case gives exact comparisons. The threshold logit comes out as a tanh of a small constant, so it stays consistent with the scaled hover and angle outputs.

I'm deciding whether the hover term should also be zeroed when legs touch the ground. If I gate it to zero, the lander would stop firing its main engine after first contact, which might be risky if it bounces. But near the ground the heuristic's target height is close to the pad, so the vertical speed term stays small anyway, and the gating should be fine.

I'm deciding how the hover term should be gated when the legs touch: with legs down, I'd like the target to fall back to the plain vertical-speed term instead of zero, so I'm sketching a second hover unit that only acts when legs are in contact.

I'm adding a second hover unit that only matters when the legs touch, so the target falls back to the vertical-speed term, and I'm setting the bias to keep the no-contact case exact.

I'm splitting the absolute-value gating into two separate units, one for each sign of the angle term, so that both read zero when a leg is touching and give the plain tanh of the angle otherwise.

Now I'm wiring the leg signal into layer two, with each leg feeding a tanh unit that gates the angle and hover terms off when the lander is touching down.

Now I'm checking whether the first-layer units can be set up to track the angle target and the hover features accurately enough, starting with a unit for the scaled sum of horizontal position and velocity.

Still writing out the weights for the first-layer units...

Still checking the layer-1 linearity for the soft hover term, and I'm working out the leg-contact unit so its scale doesn't distort the vertical-speed target.

Still writing out the layer-2 weights, starting with the first gated unit for the angle term.

Still writing out the layer-2 weights, this time the gate for the hover term with its leg-driven offset.

Still working out the second-layer weights for the hover term, checking that the leg-gated offset keeps the no-contact case exact.

Still working out the soft-clip and gating constants for the first and second layers, and I'm deciding whether to raise the gate offset to M=12 for extra margin against large angular velocity on impact.

Now I'm checking the tie-breaking case, where the angle unit L1 must cancel to zero when no legs touch, since the partner gate isn't in place yet. I'm going to add a separate gate unit so the angle term reads exactly zero during contact.

Still working out the gate offset for the angle units: they need to cancel to zero when legs touch, but match the plain tanh terms otherwise.

Still working out the remaining weights: the leftover first-layer units stay zero, and the second-layer weights for the hover and angle gates need to be overwritten across rows 0 through 6.

Still working out the second-layer weights, filling in the remaining gate entries for the angle and hover units across the first seven inputs.

Still checking the heuristic's sign convention for the angle target, and whether a positive angle under the current weights actually fires the left engine.

Checking the soft-clip against the clip boundary, I'm noting it only reaches 0.4 asymptotically, so 0.358 versus 0.4 is a small gap that's acceptable. Then I'm testing the |x| approximation at x=0.1, where the sum of the two tanh terms comes out near 0.014 rather than 0.1, so the approximation underestimates small horizontal offsets.

Checking the |x| approximation with a larger scale: at x=0.1 the scaled version gives about 0.057 instead of 0.014, which tracks the target much better, and at x=1 it stays near 1.49.

Now I'm checking how the leg-gated angle term behaves at the 0.1 scale, and confirming that a bounded drop in vertical speed still keeps the hover target on track.

Still writing out the first-layer weights, filling in the position, velocity, and angle rows.

Still writing out the second-layer weights, setting the hover and angle gates with their leg-driven offsets.

Still writing out the remaining second-layer weights and the output-layer rows, setting the gate offsets and the final pattern of signs.

Still checking the remaining weight rows and the bias values, making sure the unused units stay at zero.

Still writing out the first-layer weight rows, which means filling in 64 values per row across eight rows.

Still writing out the first-layer weight rows, filling in the position and angle entries across the 64 columns.

Still writing out the weight rows for the first layer and the bias values, filling in the remaining zero entries.

