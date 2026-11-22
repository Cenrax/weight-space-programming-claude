The policy is firing the main engine about 58% of the time just to keep vertical speed near zero, which is why the lander hovers around y≈0.6 and never descends. Rewriting the network as a heuristic controller is on the table, since tanh units can approximate linear functions in a small-input regime, and I'm about to look at the standard heuristic.

Still writing the heuristic controller...

Still working out the hidden-unit scaling for the heuristic's linear terms.

Still working out how the tanh layers can carry the clipped angle target through the network.

Still working out how to approximate the abs and clip terms with tanh units, accepting a small error in the middle range.

Still working out how to approximate the absolute value with a combination of tanh units, using a bump-shaped valley for the hover target.

Still working out how to get an even, valley-shaped term from tanh units, using the sum of two mirrored tanh terms whose curvature at the center gives an approximate x² behavior.

Still working out how to approximate the absolute value with tanh units, trying a valley shape built from a pair of mirrored tanh terms.

Still working out how to get an even, valley-shaped term from tanh units for the absolute value, and whether a softplus-like shape could do the job instead.

Still working out how to approximate the absolute value with a staircase of shifted tanh steps, each one adding a fixed height once |x| passes a threshold.

Still working out how to approximate the absolute value, and whether a staircase of tanh steps would be good enough to keep the hover target from being too far off.

Still working out how to approximate |x| with a pair of mirrored tanh terms, which gives a sigmoid-like rise in |x| that saturates at 2·tanh(b).

Still working out the staircase: I'll place steps at 0.1, 0.3, 0.5, and 0.7, each adding 0.2 once |x| passes its threshold, with k=5 so the transitions overlap and the sum stays close to linear.

Still working out the offset at x=0: the staircase terms with small thresholds sum to roughly 0.13, so I'll need to correct for that baseline.

Still working out the absolute-value term, and I'm going to replace the pairwise valley with a staircase of four tanh steps, then subtract the small constant offset at x=0.

Still working out the layer-1 units and how they feed the hover and angle terms.

Working out the leg gating: when both legs are touching, I want the two side-thruster actions shut off, so I'm planning to push large negative values into those logits from the leg inputs, leaving the hover term to decide between the main engine and noop.

Still working out the leg gating: I'm adding a negative offset to the hover logit when both legs are touching, so the small position term can't keep the engine firing near the pad.

Now I'm working out the leg penalty for the hover logit: subtracting a small amount per touching leg so the engine stays off at landing, though I'm worried that a large horizontal offset could still keep it firing with both legs down.

Still working out the leg gating on the hover logit, checking whether a small per-leg penalty keeps the engine off once both legs touch down.

Now I'm checking the leg penalty on the hover logit, which gives -0.045 at |x|=0.2 with both legs down and 0.005 with one leg, both below the noop threshold. Next I need to express these linear terms using near-linear tanh units, given the ranges for x, y, vx, vy, θ and ω.

Still working out the first layer: one unit soft-clips the angle target, and another linearly approximates the angle-rate term.

Still working out the first-layer units: one soft-clips the angle target, one linearly approximates the angle-rate term, and a third covers the hover term. Next I'm setting up the absolute-value steps on the x input.

Still working out the absolute-value staircase, checking the constant offset at x=0 for the step terms.

Checking the staircase at x=0.2 by evaluating each step's tanh pair and summing the contributions.

Checking the staircase at x=0.4 now, term by term, to see how well the smoothed steps track |x|.

Still working out the staircase offset: the smoothed steps sum to about 0.13 at x=0, so subtracting that baseline pulls the estimate well below |x| at the middle range.

Checking how the staircase scales: at x=0.2 the sum minus the baseline comes to about 0.09, and at 0.4 about 0.27, so it undershoots |x| in the middle range. I'm considering shifting the steps outward and scaling the hover coefficient up by roughly 1.3 to compensate.

Checking the staircase sums: the four steps total about 0.46 at x=0.6, and subtracting the baseline gives roughly |x| − 0.13 once |x| is past 0.3. Near zero the curve is flatter, more of a dead zone. I'll keep the 0.55 scale for now, accepting the small undershoot, and consider a finer step spacing around 0.05.

Setting the step sharpness to k=10 should shrink the offset at x=0 to about 0.05, so the staircase tracks |x| more closely, with only small ripples.

Still working out the layer-2 units, setting up the angle term with a tanh that feeds the main-engine logit.

Still working out the layer-2 logits: the angle term passes through a tanh with a small scale so the leg-gating stays linear, and I'm checking that comparing the hover and angle values through the same tanh preserves their ordering.

Still working out the second-layer gate for the hover term, setting it up so it can be compared against the scaled angle term.

Still working out the second-layer gate for the hover term, folding in the scaled absolute-value staircase and the per-leg penalty.

Still working out the bias term for the second-layer hover unit, computing the baseline S0 at k=10 so I can finish setting its constant.

Checking the staircase sign at x=0 by summing the tanh terms, the leg penalty and the bias come out to cancel, so the offset holds.

Still working out the layer-2 gates: the angle and hover terms each get a tanh with a small scale, and the leg-contact unit pushes the side-thruster logits down, with the per-leg penalty folded into the hover gate.

Still working out the weights: I need to zero out the layer-3 rows for the unused layer-2 units, and keep the layer-2 columns for the used units at the values I've settled on.

Next I'm replacing the first-layer weights wholesale and zeroing the unused units, so their outputs are exactly zero and I don't have to edit each layer-2 column separately. Then I'll fill in the layer-2 rows for the twelve used units.

Still working out the first-layer weights for the angle and hover units, and checking that the unused units output exactly zero so the later layers stay clean.

Now I'm filling in the first-layer weights for the absolute-value steps on x, with the hover and angle units set up alongside them.

Still working out the layer-2 gate for the angle term, checking that the hover and angle units stay comparable through the same tanh.

Still writing the layer-3 logits: the engine-off logit gets a constant 0.05 bias, and the side-thruster and main-engine logits each pick up a tanh-gated term, so I'm checking that the angle-target comparison lines up with the 0.05 threshold.

Checking the heuristic's angle-correction thresholds against the gymnasium reference, and I'm reasoning that a positive angle target should fire the left orientation engine. I'm going to trust that the standard heuristic is known to work, while noting some landings may miss the pad and the soft-clip at 0.4 might add a small error.

The next part checks the episode's termination after landing, and confirms the legs-touching case suppresses the side and main engine outputs. It also sanity-checks the top hover-height term at the extreme altitude, which still keeps its argument small. Last, it records that the failure is a hover near altitude 0.6–1.1 where vertical speed stays near -0.03 and the lander never descends.

Now I'm working out how the weights for the first layer should be written out, one row at a time.

Still writing out the first-layer weight rows and the second-layer rows for the used units...

Now I'm filling in the layer-2 rows, writing out the 64 entries for each of the used units so the zeros line up.

Still writing out the first-layer weight rows, one group of eight values at a time.

Still writing out the first-layer weight rows...

Still writing out the first-layer weight rows...

Checking the hover threshold at the start: with x near zero, y at 1.4 and vy at -0.5, the hover target comes out to -0.45, so the controller does nothing and the lander falls. The descent speed then scales with height, which matches the standard heuristic.

