I'm aiming for a controller that works without testing, so I'll override the network weights to reproduce the known gymnasium heuristic, which sets a target angle from the state and clamps it to a fixed range.

Still writing the heuristic logic, mapping the target angle and hover thresholds onto the action choice...

Working through the weight edits, I'm weighing whether zeroing an entire column of W2 is worth roughly 288 individual edits, since a few columns would mean a lot of lines. Spreading the designated units through every layer-1 row looks fragile, because untouched hidden units could add up to noticeable noise even when tanh saturates. Leaning toward a near-linear design where layer 1 and layer 2 both work in a small-signal regime, so the output layer can reproduce the heuristic with fewer edits.

Zeroing whole W1 rows and b1 entries for the unused hidden units is far cheaper than editing W2 column by column, since those units then output exactly zero and W2 only needs replacing for the rows I actually use.

Next I'm working out how to zero the unused hidden units so their outputs collapse to zero, which means only the rows feeding the designated units need real values. Then I'll set the second-layer biases and output weights so only the chosen outputs carry signal. The remaining question is the nonlinearity for the clipping step.

Now I'm mapping the decision logic onto four logits: a constant threshold for doing nothing, hover_todo for the main engine, angle_todo for the left action, and its negation for the right. The argmax then reproduces the heuristic, since the larger of the two side logits is exactly |angle_todo|.

Now I'm deciding the decision logic can be expressed as four linear logits, so the argmax reproduces the heuristic. The remaining work is approximating the clipping of the angle target and the overall shape of the inputs.

Now I'm trying to get |x| out of the tanh units, since a plain sum of tanh(kx) and tanh(-kx) cancels to zero and gives no even part. I'm considering whether a bias term on each unit could break that symmetry enough to approximate the absolute value.

Trying to get an even, absolute-value-like response out of tanh units, I'm checking whether shifting the inputs by a bias gives a symmetric pair whose sum approximates |x| near zero.

Still trying to get an even, absolute-value-like response from the tanh units, so I'm checking whether a shifted pair of tanh terms can stand in for |x| near zero, and whether a soft step on a shifted input gives a usable approximation.

Still working out how to get an absolute-value-like response from the tanh units, now by stacking several shifted bumps so they add up to an approximation of |x|.

Still weighing a quadratic against the true absolute value for the hover target, since a quadratic would underestimate it for small x, which is where the lander usually starts. I'm checking whether that error actually matters for the descent, because the controller only needs to keep the lander over the pad while it slows down.

Checking whether the lander's descent rate is fast enough that the hover target's small-x error barely matters.

Now I'm trying to get an even, absolute-value-like response out of the hidden units, considering a set of shifted sigmoid-style steps that could add up to |x| over the input range.

Weighing a staircase of sigmoid steps at several offsets to build up |x|, with a few spaced bumps instead of ten, so the hover target can be approximated without too many extra weight edits.

Now I'm approximating |x| with a staircase of sigmoid steps at offsets 0.1, 0.3, 0.5, 0.7 and 0.9, each contributing a 0.2 increment. A quick check at x=0 shows the two sides together give about 0.108, so the near-zero region is still roughly handled.

Checking the staircase with a steeper slope, k=20: the offset terms are smaller, so |x| at zero comes out near 0.05, and the error stays under about 0.05 across the range. That is negligible for the hover target, so the approximation works.

Now I'm settling on eight units for the staircase, at offsets 0.1, 0.3, 0.5 and 0.7, with steepness 20 so the step pattern stays sharp enough near zero.

Next I'm working out the leg-contact case: once the legs touch down, the side engines should be suppressed and the main engine only fires if the descent rate is still fast.

Now I'm working out how to gate the hover term on leg contact, so the main engine doesn't fire from the small residual target once the lander is down.

Weighing whether to suppress the main engine when the legs touch, since a bouncing lander with one leg down might still need cushioning, versus simply cutting it off on contact. Considering splitting the hover term into separate units so the leg signal can gate only the position part instead of the whole thing.

Now I'm settling the layer-1 design: one unit for the soft-clipped angle target, eight abs-approximating units, and linear passthroughs for height, vertical speed, angle, angular velocity and legs, each with a small gain so they stay near-linear.

Now I'm folding the angle and angular-velocity terms into a single layer-1 passthrough, then letting the second layer combine it with the soft-clipped target.

Now I'm checking whether the comparison survives the tanh squashing: since tanh is monotone and odd, comparing the hover term against the absolute angle term after the same tanh scale gives the same ordering as comparing them directly, so the argmax is unaffected.

Now I'm working out the gating for leg contact, where the side engines should be cut and the hover term kept from firing the main engine on the ground.

Now I'm working out how to gate the hover term on leg contact: the side engines get cut with a large negative weight on the output, and the hover target's residual position error near the ground needs handling so the main engine doesn't fire from it.

Checking where the lander's resting y-observation lands, since the legs sit about 0.6 below the body center, so on the pad the position term stays near zero.

Checking the resting height observation, I estimate the leg bottoms sit about 0.85 below the lander's center, so on the pad the position term only comes out to roughly 0.03. Without any correction, the hover term would still pick up a small contribution from the abs approximation even at x=0, which I need to account for.

Checking the resting height again: with the legs touching down, the hover term only picks up a small residual from the abs approximation, so it stays under the firing threshold. I'll also nudge the hover unit down slightly once the legs are in contact, so the main engine stays quiet on the pad, and when the lander is at rest with no engines firing, it should settle and sleep.

Writing the heuristic's angle and hover target code now, recalling the exact gymnasium version...

Still writing the heuristic, now checking the leg-contact override and the final action choice against the fixed thresholds.

Now I'm setting up the first layer's concrete units, starting with one that combines the cart position and horizontal velocity into a single tanh term.

Still setting the first-layer weights, with a gain of 0.25 so the angle and angular-velocity passthrough stays nearly linear, about 1% error.

Still writing the weights for the abs units, with the shifted offsets and steepness of 10 on both sides.

Still setting the second-layer weights for the angle-target unit, scaling the angle and angular-velocity contributions so the combined term tracks the heuristic's angle_todo.

Now I'm setting the second-layer hover unit, where the absolute-value approximation feeds in with a weight of 0.275 and the vertical terms with 4, so the hover target tracks the heuristic's hover_todo.

Still working out the second-layer hover unit's weights, giving it the vertical terms and the abs-approximation contributions so it tracks the heuristic's hover target, then folding in a small negative leg term so the main engine stays off on touchdown.

Still checking the saturation margins on the hover and angle units, since both could sit near 1 and blur their ordering.

Still working out the output logits, where the bias for the first action comes to about 0.0997 from tanh(0.1).

Now I'm setting the output layer: the first action's bias at about 0.0997, and the side-engine and main-engine logits wired to the angle and hover targets, with the leg-contact term cutting the side engines.

Checking the absolute-value approximation units now, making sure each one's offset and steepness come out right.

Now I'm checking the precision of the passthrough for the hover term, since the tanh squashing of the vertical inputs adds only a small error near the threshold.

Now I'm filling in the first-layer weight matrix row by row, mostly zeros, with the x-position row carrying the abs-approximation units.

Now I'm reviewing the remaining first-layer biases and the second-layer weights, which set the hover and angle units to fire on the heuristic's thresholds.

Writing out the first-layer weight rows now, with the x-position row carrying the abs-approximation units.

Still filling in the first-layer and second-layer weight matrices, setting the remaining rows and biases to the values I worked out.

Writing out the zero-padded weight rows for the third layer now...

Still writing out the first-layer weight rows, with the zero-padded entries filling the rest of each row.

Still filling in the first-layer and second-layer weight rows with the zero-padded values.

Still filling in the zero-padded weight rows, now checking the second-layer values for the angle and hover units.

