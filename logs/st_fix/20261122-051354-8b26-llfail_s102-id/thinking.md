I'm planning to rely on a known heuristic controller from gymnasium, wiring hidden units with roughly linear tanh activations to approximate it and zeroing out the rest. I'm looking at its angle target, built from the pole angle and angular velocity, clipped to a small range, along with a fixed hover target.

Still writing the action-selection logic...

I'm settling the logits as linear functions of the state: the angle and hover terms get compared against a small threshold, and the clipped angle target and the absolute pole position feed into them. Using small tanh inputs keeps the layers close to linear, so I'm checking whether the clip on the angle target needs any nonlinearity at all.

Clipping the angle target can itself be a tanh unit, since tanh of the scaled sum saturates the same way the clip does. The hover target's absolute value is harder to linearize, so I'm considering whether an even combination of tanh units could approximate it, or whether I can drop that term altogether.

I'm working out how to approximate the |x| term in the hover target with tanh units, since a single tanh can't produce an even function. Two shifted tanh units mirrored around zero might sum to something that grows with the absolute value of the horizontal position, so I'm checking whether that's close enough to be worth keeping.

I'm checking the even-function trick numerically: with the two tanh units, the sum grows with |x| but the ratio of the scaled differences doesn't yet match the target 0.55|x| slope.

I'm testing a slightly different scale and offset for the two tanh units, since the current fit underestimates the hover target near zero, and I'm checking whether a larger slope gets closer to the ideal values.

I'm checking a pair of tanh units with a = 3 and c = -1 to see how closely their summed, even-shaped output tracks |x| across a few sample points.

I'm checking the scaling on the two tanh units against the 0.55|x| target: they come out near 0.08, 0.28, 0.44 and 0.55 at the sample points, so the fit is decent. Layer two would still need to pass those features through roughly linearly, and I'm wondering whether the argmax comparisons survive that.

I'm noting that since tanh is strictly monotonic, each logit can be a tanh of a scaled linear quantity, so the argmax matches the comparisons in the heuristic. Using moderate scaling should keep the values from saturating to ties.

Now I'm making the leg-contact override linear: pushing the angle-related logits down with a large negative weight from the leg inputs, so that after touchdown only the vertical-speed term can win.

Still working through the leg-contact part: the plan is to subtract a large constant from the angle-related logits when the legs touch down, and leave the hover logit alone since it already reduces to the vertical-speed term on the pad.

I'm settling on a layer-2 scale of 1 so the tanh stays monotonic and the comparisons survive, and I'm setting a leg-contact weight of -3 so any touchdown pushes the angle-related logits far below the others.

Setting the bias and the zero column aside, I'm figuring out how the third-layer weights map onto the logits. I'll leave logit0 at zero, and I'm planning to fill the remaining W3 rows so each logit reads from its matching hidden unit.

Now I'm figuring out the first-layer weights, which means filling in all eight rows with 64 values each, and then the bias terms for that layer.

Now I'm working out the remaining weight layout: the first-layer rows and bias, then which second-layer rows actually need values, with unused units zeroed so they contribute nothing.

Now I'm defining the first-layer features as a linear mix of angle error and angular velocity, with the angle target taken as the clipped value.

I'm setting the first layer's angle-target unit as a soft clip of the shifted horizontal and velocity terms, roughly matching slope one near zero. I'm also checking whether a smaller scale on the angle-velocity unit keeps its tanh close to linear, and settling on a factor of 0.25.

I'm defining the remaining first-layer features: a tanh of the scaled pole-and-velocity mix for the angle term, a tanh of the shifted vertical position and speed for the hover term, two mirrored tanh units of the horizontal position for the |x| part, and a leg-contact unit.

Checking whether the tanh units and the leg-contact weights hold up in the second layer, and keeping the scaling small so the comparisons don't saturate.

Still working out the weights for the two leg-contact-suppressed logits, and I'm checking how the third hidden unit's bias and weights shape the hover logit once the legs touch down.

Checking the hover term numerically: at the starting state, y is 1.4 and vy is -0.5, so the tanh argument stays small and the linear approximation holds. I'm now going to sanity-check the heuristic's dynamics using the same observation values.

I'm checking the heuristic's angle target and hover target against the state layout so the observation indices line up correctly.

Checking the sign convention here: angle_targ is 0.5x + vx, so for a lander to the right it's positive, and a positive angle tilts the thrust to push it back toward center. The soft clip on that target is 0.4·tanh(z/0.4), which stays close to linear near zero, so I'll keep it.

Still setting the third-layer weights: I'll put the identity-like mapping on rows 1 through 3 and zero out row 0 and the bias, so logit0 stays at zero and the unused second-layer units contribute nothing.

Next I'm setting the second-layer weights so that only units 1 through 3 carry values, with the rest zeroed so they output exactly zero. Then I'm filling in the first-layer rows across all 64 columns, with the matching biases.

Still filling in the first-layer weights, now setting the input-to-unit coefficients for the angle-target, angle-velocity, hover and leg-contact units.

Still filling in the second-layer weights, setting the angle and hover columns to the planned values and leaving the rest at zero.

Checking the second-layer bias for the hover unit, which works out to 0.116 from the hover offset. Then I want to confirm the heuristic's hover threshold still lines up with the logit comparisons once the legs are in contact.

I'm checking the initial state numerically: with x near zero and vx around 0.58, the angle target comes out to roughly 0.36, which is within the clip. I'm also noting that the heuristic is imperfect, occasionally failing, so the approximation won't be exact. Last, I'm looking at the original network's behavior, which hovers with the main engine firing often, never descends, drifts sideways, and runs out the clock without landing.

Now I'm writing out the 64-entry weight rows for each layer, padding them with zeros after the few nonzero values.

Still filling in the 64-entry weight rows, padding each with zeros after the few nonzero values.

Still filling in the bias rows and the zeroed padding for the second layer.

