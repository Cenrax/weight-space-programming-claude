The policy hovers without ever descending and drifts right, and the main engine fires far too often, about 586 of 1000 steps, with the lander sitting around height 0.8 to 1.0. Since I can't run anything, I'm considering hand-building the network to reproduce the gymnasium heuristic controller, with near-linear hidden units so the argmax follows the heuristic's decisions.

Still writing the heuristic controller as a piecewise network...

I'm working out how the logits can reproduce the heuristic's choices: setting the hover logit against the absolute angle term and the side-thrust logits against the angle sign should match the heuristic's ordering, with the remaining gap being the tie-breaking at the edge cases.

Checking whether the logits are linear in the angle and hover terms, and noting that when the angle term is under 0.05 neither side action fires, so the zero action wins, matching the heuristic. Next I'm planning to use small-scale tanh units in their near-linear range to build the angle target and hover target, starting with the clipped angle target from the first two state inputs.

I'm approximating the clipped angle target with a scaled tanh, so the angle target becomes 0.4 times a tanh unit. That gives the angle error term as 0.2 of that unit minus the scaled angular velocity and the second velocity input. For the angular velocity, I'll use a tanh unit with a small scale so it stays nearly linear.

Now I'm handling the leg-contact case: when the legs touch, the angle term should drop to zero and the hover term should reduce to a damping on vertical speed. A plain linear layer can't gate like that, so I'm looking at how to fold it into the second layer's tanh units.

Next I'm considering whether to force the do-nothing action once any leg touches, since the heuristic would only fire the main engine there if the lander is still falling faster than about 0.1.

Checking the leg-contact numbers: the descent speed works out to about 0.1 obs units, which is gentle enough that doing nothing once a leg touches should be safe, though I'm still weighing whether a bounce could make the contact flag flicker.

I'm going to cover the leg-contact gating next: a big bias on the do-nothing logit whenever a leg touches, since the legs input is 0 or 1 and the other logits stay bounded under about 2 in magnitude.

Still working out the leg-contact case: I'm weighing a big bias against the side-engine logits whenever a leg touches, and folding the heuristic's main-engine check into the hover logit.

I'm considering whether the ground-contact hover term would still push the main engine on during rest, since the off-pad horizontal term could clear the threshold. Forcing a do-nothing action once a leg touches seems simpler than trying to gate the hover logits.

Still working out how to approximate the absolute value of the horizontal offset with tanh units, since a plain linear layer can't produce it.

I'm checking whether an even function can come out of a pair of tanh units, since the sum of tanh(b + ax) and tanh(b − ax) is symmetric in x, and how its curvature sign depends on the sign of the offset b.

I'm checking how a pair of tanh units with an offset bias gives an even function of x: the curvature near zero follows the sign of the bias, so with a negative bias the sum grows from zero roughly like a smoothed |x|. It won't match 0.55|x| exactly, but it should be close enough for the heuristic's purposes.

Still working out how to get the absolute value of the horizontal offset from tanh units alone, since a single linear layer can't produce it. I'm weighing a piecewise sum of step-like units against a smooth even bump built from a pair of tanh units, and leaning toward the smooth version as close enough for the heuristic.

Next I'm testing the even-function bump numerically: with a=3 and b=-1, the sum of the two shifted tanh units minus their offset gives about 0.057 at x=0.1 and 0.22 at x=0.2, so I'm checking how closely that tracks 0.55|x| over the range I care about.

Checking the next pair of points: at x=0.5 the pair gives about 0.999 against a target of 0.275, and at x=0.2 it gives 0.22 against 0.11, so the curve is too steep and too convex near zero. Multiple pairs with different scales might bring the shape closer to 0.55|x|.

Still working out how to build |x| from tanh units, and I'm considering a sum of step-like thresholds at spaced points rather than a single smooth pair.

I'm weighing whether to approximate the absolute horizontal offset as a staircase of many step-like tanh units, which would be accurate but take around twenty units, or to drop the term altogether. Thinking about the heuristic, the hover target pushes the lander to descend more slowly when it is far from center, and that slower descent buys time for horizontal correction, so the precision of the term may not matter much.

I'm settling on approximating the absolute horizontal offset with a staircase of step-like tanh units across a handful of thresholds, since the main engine's hover term only needs to be roughly right.

Now I'm setting up the staircase: spacing the thresholds at 0.05 to 0.8 and using a steep slope so each step stays sharp but smooth, so the sum of the paired tanh units approximates |x| across the range.

Working on a staircase of tanh steps to approximate the absolute value, and then I'll subtract the value at zero so the function starts from zero.

Still working out the absolute value: I'm settling on a staircase of steps with thresholds about 0.1 apart, and I'm counting how many units that needs, since using fewer thresholds near zero could save some.

Now I'm settling the hover term as a staircase of steep tanh steps, about 0.1 apart, so the sum tracks 0.55|x| and the offset at zero gets subtracted out. Then I'll feed those units into the second-layer tanh with a scale of about 0.2.

Working out the layer-one scaling: I'm setting the input units to a small gain so they stay near linear across the range, then compensating with the second-layer weight.

Next I'm setting up the layer-one units as near-linear combinations of the state, scaled down so tanh stays close to linear, starting with the horizontal-plus-vertical part of the hover term and the angle term for the angle-adjustment logit.

Still working out the constant term so the even part of the staircase is zero at the origin, and I'm setting the hover input to the scaled staircase plus the linear part.

Still writing the output layer: the hover-gate unit gets a scaled weight, and the angle and side gates take their offsets from the same staircase-based terms.

Now I'm settling the weights so the unused hidden units drop out: I'll zero the output-layer rows for everything except the four gate units, rather than rewriting the full 72-by-72 second-layer matrix.

Still working out the network weights: I'm planning to zero out the unused second-layer columns and set only the input weights for the layer-one units I need.

Still working out the weight layout: I'm replacing the first-layer rows and biases outright, then setting only the second-layer entries that connect the used units, and finally overwriting the output weights.

Setting up the first-layer units now: one for the angle-target term from the angle and its rate, one for the horizontal-velocity part of the angle logit, and another for the hover-related linear part.

Still writing the first-layer units: the angle term, the linear pieces for the hover and angle logits, and the leg unit, then the staircase of positive and negative tanh steps for |x|, with the thresholds set at 0.05 to 0.55 in steps of 0.1.

Checking the staircase's smoothness: with steps 0.1 apart and a steepness of 10, the transitions are fairly soft, so the sum only roughly tracks a straight ramp in the gaps between thresholds.

Checking the staircase's smoothness came out close to unit slope, so the steps blend into a near-straight ramp. Now I'm working out the constant term C as a sum of tanh values at the thresholds.

Checking the constant: the tanh terms sum to about 0.535, so the offset cancels and g(0) comes out to zero. Near the origin the staircase is even and rounded, so it approximates |x| reasonably, and I'm now looking at how it behaves for larger offsets.

Checking the saturation point now: at x=0.6 the positive steps are nearly all on while the negative ones are still close to their limits, so I'm adding up the tanh terms to see how the staircase sum behaves there.

I'm checking the staircase's value at x=0.3: the positive and negative step sums cancel, so the result comes out to about 0.235, which is lower than |x| would be there.

I'm checking the staircase's value at x=0.3 and finding it comes out to 0.235, about 0.065 lower than |x|, because the first threshold is already partly on at zero.

Checking the zero-offset choice: dropping the subtraction at the origin leaves a small positive bias near center, so the hover target sits slightly above zero there.

Checking whether the hover target should sit a bit above zero at the landing point: I'm reconsidering the constant offset, and leaning toward a small positive value so the descent slows near the ground.

I'm reconsidering the constant offset: with the full staircase it comes out near 0.036 at the center, so I'm weighing whether to set it to 0.56 or keep it at 0.6, since the small offset should only slightly slow the final descent.

Checking the heuristic's sign conventions now, starting with the angle target from the lander's angle and angular velocity.

Still writing the heuristic's angle and hover logic: the hover target follows the horizontal offset, and the angle-todo term uses the angle error and angular velocity, with legs-in-contact overriding both.

Writing the heuristic's override logic now...

Checking whether the leg-contact override holds up: Box2D may put the lander to sleep after resting, and a bounce off the ground could briefly flip the hover term, but I'm fairly sure the heuristic itself already handles this.

Still working out the hidden-layer weights: the angle unit's pre-activation is scaled down to about 0.02 times the angle target plus a linear term, and the hover unit is built from the scaled staircase plus its own linear part.

Still writing the output weights: I'm setting the hover-related second-layer entry to a scaled tanh term, and the remaining entries to plain constants.

Still writing the second-layer weights: I'm setting the first three columns for the angle, hover, and leg units, with the hover bias adjusted to about 0.016.

Still writing the first-layer weight rows for the x and y inputs.

Still writing the first-layer weights: I'm filling in the remaining input rows for the velocity and angle terms, and setting the biases for the staircase units.

Checking the side-engine convention: action 1 fires the left orientation engine, and the heuristic picks it when the angle target is above the current angle.

Tracing the diagnosis: the lander sits near height 0.8 to 1.0 with vertical speed around zero, and the main engine fires about 59% of the time. The hover bias is too strong toward firing the main engine, so any slight downward speed tips the choice to main and the lander never descends.

Now I'm checking the action-0 behavior: no-op never wins, since its bias and the small column-0 weights keep it below the thrust options, so the lander always fires an engine. That would cancel gravity and explain the endless hovering.

Writing the weight matrix row by row now...

Writing the remaining weight rows now...

Checking the constant and the final tanh output weights: the angle-target term comes out to about 0.4 at saturation, and in the linear range it scales with slope 1, so the mapping holds.

