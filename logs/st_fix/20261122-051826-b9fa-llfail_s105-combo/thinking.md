I'm going to build a working policy by setting the weights directly, reusing hidden units to reproduce the known gymnasium heuristic controller, which is roughly linear and reliably scores around 200.

I'm settling the decision logic: the hover action wins when its target exceeds the absolute angle error and the threshold, otherwise the larger of the two angle directions takes over, so I can map it onto four linear logits and let argmax pick the action.

I'm checking how the leg-contact case changes things: on the ground the heuristic zeroes the angle term and makes the hover term roughly a function of vertical speed. I could gate the logits on leg contact, but the hover term already comes out to about -0.5·vy when grounded, so I'm leaning toward folding that into the linear logit and handling the rest with a constant penalty.

I'm handling the leg-contact case by subtracting a penalty from the angle logits whenever a leg touches down, and I'm working out how to make the clip and the absolute value in the hover target roughly linear with a few tanh units.

I'm weighing whether the absolute value in the hover target can be approximated with a few tanh units, perhaps by building an even bump from the difference of two shifted tanh functions. That's getting complicated, so I'm considering dropping the hover target altogether.

I'm trying to get |x| from a few tanh units, using a difference of shifted tanh curves to form something close to a bump, and I'm checking whether the result is good enough to keep the hover term.

I'm checking how close the tanh-difference bump comes to |x|: at x=0 it gives 0, at x=0.3 about 0.49, and at x=1 about 1.40, so it's monotone and even but not a clean match to |x|.

I'm checking whether the abs term in the hover target can be handled by layer 1 as a soft clip, with the layer 2 units kept nearly linear and the scaling pushed into the output weights. I'm considering computing angle_todo and hover_todo directly in that linear regime and letting the output logits read from them.

I'm noticing that the tanh monotonicity argument still works with a shared scale k: if both the hover and angle terms pass through the same odd, increasing function, their comparison against each other and against the threshold is preserved. So I can let layer 2 carry the nonlinear values H and A directly, with logits set to H, A, -A, and a constant for the hover action.

I'm working out the layer-1 scaling: if each tanh unit runs on a small weight, it stays close to linear across the input range, so the hidden layer can be read as a linear map that the output weights then undo.

I'm going to use one layer-1 unit for the soft-clipped angle target, tanh((0.5x + vx)/0.4), which is roughly 0.4 times that unit, and a second for the linear angle term with small weights so it stays near-linear.

I'm writing the angle and hover terms as tanh units, with the absolute value approximated by a pair of extra units, and I'm leaving the leg-contact handling for the next step.

I'm checking the leg-contact case: when a leg touches, the angle logits should drop, and the hover term should reduce to roughly -0.5·vy with y near zero on the ground.

I'm handling the leg-contact case with a layer-1 unit that fires whenever either leg touches, then feeding a gated version into the output weights so the angle logits get pushed down. I'm making the penalty strong enough, around -3, that it still wins even when the angle term is near its maximum.

I'm checking the heuristic's angle target, which is built from the angle and the horizontal velocity, and I'm thinking through how the leg-contact branch zeroes it out.

I'm continuing the heuristic's angle target clamp and the hover and angle todo formulas, including the leg-contact override where the angle term zeroes out and the hover term reduces to a vertical-speed function. This is the same code we were already writing, so I'm still working through the controller's branching.

I'm working out an approximation for |x| from a few tanh units, since the heuristic's hover target scales the absolute horizontal position, and I'm considering whether paired shifted tanh terms can stand in for it.

I'm approximating the hover target's absolute value with a sum of shifted tanh pairs, each acting as a soft step around a chosen width, so the bump shape covers the useful input range.

I'm checking whether a pair of shifted tanh terms, g(x) = tanh(c + bx) + tanh(c - bx), gives a usable even, decreasing bump in |x|, starting at 2·tanh(c) at x=0 and falling toward zero as |x| grows.

I'm checking the tanh-difference bump against |x| at a few points, and considering whether summing several of these bumps at different widths would track the target more closely.

I'm going with three tanh pairs centered at 0.15, 0.4, and 0.75 with sharpness 6, so the staircase-like smoothing tracks the absolute value of the horizontal position over the useful range.

I'm weighing a smoother way to approximate |x|: using several shifted tanh pairs as soft steps, each contributing a fixed height, and accepting a small constant offset near zero that I could subtract out.

I'm working out how to zero out the existing weights so only the new tanh units affect the output, which means clearing the W3 rows and the W2 columns feeding the units I reuse.

I'm planning to zero out the unused weights so only the new tanh units affect the output, which means editing the individual W2 entries for each reused unit rather than rewriting whole rows.

I'm zeroing out the W1 rows and bias so the unused hidden units output nothing, which means the remaining h2 columns only need weights for the units I actually use.

Next I'm settling the zeroing strategy: replace the first-layer rows wholesale so unused units output zero, then clear the second-layer rows for the units I keep.

Writing out the weight edits now: I'm replacing the first-layer rows so the unused units output zero, then setting the second-layer entries for the units I keep.

Writing out the layer-1 weight entries now, starting with the units that track horizontal and vertical velocity and the leg-contact signal...

Writing out the staircase units for |x| now: eight tanh units with sharpness 8, shifted to the four step centers on each side, so their sum tracks the absolute horizontal position.

Checking the absolute-value approximation at x=0.5: the positive-side units sum to roughly zero, and the negative-side ones saturate near -1, so I'm verifying how close the staircase comes to the true value there.

Checking the absolute-value approximation at x=0.25 and x=0.5, the staircase sums land close enough to the true value that the offset of 0.97 looks like a reasonable compromise, so I'm moving on to the x=1 case.

I'm settling on the layer-2 scale and checking that the angle and hover targets stay within a usable range, so the tanh outputs don't saturate.

I'm checking that the tanh comparison preserves the ordering: since tanh is odd and monotone, the hover term beating the absolute angle term means the same thing before and after squashing. I'm also confirming the threshold value and setting up the leg-contact unit, which comes out near 0.96 when one leg touches.

Still working out how the leg-contact term interacts with the y offset, since the lander's resting height above the pad affects the hover target.

Working out the expected resting height: the legs sit roughly 0.6 below the lander's center, so on the pad the y observation should land near zero, and with an off-center x the hover target would be around 0.035 from the horizontal term alone.

I'm checking whether the leg-contact term is enough to keep the main engine from firing on the ground, since the hover target sits close to the threshold when the lander rests near the pad. I'm weighing a small negative leg weight on the hover unit, which would pull the target down on contact but would still let a real downward speed trigger the engine.

Working out the lander's resting height next: the leg centers sit about 0.6 below the lander's center, tilted by the joint angle, so I need the leg's angle from its joint limits and motor direction to pin down how far the lander sits above the pad.

Working out the leg's position: with the joint angle near 0.4 and the leg's local anchor at (0.667, -0.6) after rotation, I'm computing where the leg center sits relative to the lander's center.

Working out the leg's lowest point: rotated by about 0.4 rad, its bottom corner sits roughly 0.565 below the lander's center.

Working out the leg geometry: if the legs angle outward and down, the lander's center sits roughly 0.56 above the pad when it rests, though if the leg is compressed further the numbers shift and I'm not sure which sign convention applies.

Checking the resting height again: the leg bottoms sit about 0.565 below the lander's center against a 0.6 offset, so the y observation comes out around -0.005 on the pad. I'm also weighing whether the legs compress under load, which would push y slightly lower.

I'm checking the ground case for the hover term: with the leg term at -0.05, it stays below threshold at small |x| unless the lander is descending faster than about 0.07. If it is, firing the main engine there is fine, since it slows the descent and the lander settles at rest anyway.

Still checking how the hover term holds up for the case where only one leg touches and the lander is tilted, since the heuristic just idles there. I also want to confirm that the main engine only fires when the hover logit beats the threshold, which matches the heuristic.

Setting the second-layer scale to 1 and filling in the weights for the hover and leg units.

Checking the tanh compression on the hidden units: the inputs stay small enough that the saturation error is under about 1%, so the linear approximations hold. The tightest case is the hover unit at the start, where the sum reaches about 0.045 and still stays under the threshold.

Still filling in the layer-1 weights for the remaining hidden units.

Still filling in the layer-1 weight rows, which are mostly zeros apart from the x-input and the leg-contact entries.

Still filling in the weight matrices: the layer-1 rows are set, and now I'm zeroing the old layer-2 entries for the active hidden units so only the intended columns carry weight.

Still filling in the weight matrices: I'm setting the layer-2 rows for the active hidden units and the bias, and checking that the hover offset holds up.

Next I'm checking the starting state: the angle target clips to 0.4, and the hover target comes out around -0.43, so the left engine is the choice there.

Checking the side-engine logic next: action 1 fires when the angle target is positive, which tilts the lander so the main thrust pushes it back toward the center. The heuristic's choice there looks consistent, so I'll keep it. The original controller seems to hover around y≈1.0–1.17 with the main engine near 58%, never actually descending.

Now I'm working out why the original controller hovers near y≈1.05 instead of descending: the altitude weights look too weak to matter, and the main-engine logit seems driven mostly by vertical velocity, so it holds vy near zero rather than steering the lander down to the pad. I'm also noticing duplicated columns in the second-layer weights, which I'll note as a likely cause of the equilibrium.

Still laying out the first-layer weight rows, using a 12-value prefix followed by zeros for each row.

Still filling in the layer-1 and layer-2 weight rows with explicit numbers.

Still filling in the remaining weight rows and bias values for the second layer.

