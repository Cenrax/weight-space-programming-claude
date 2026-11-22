The lander just hovers around the middle height and never actually descends, with the main engine firing almost 60% of the time to hold vertical speed near zero. Tweaking the weights directly without testing seems risky, so I'm considering replacing the whole network with a hand-built controller, using some hidden units to approximate the linear features it needs.

Still working out the decision logic for the hand-built controller...

Working out the decision logic as four linear logits: a constant baseline for idle, plus the angle and hover terms, so that argmax reproduces the heuristic's branches. The clip, the absolute value, and the leg override still need separate handling.

Now I'm working out how to get the hidden layers to compute the linear features A and H, scaling the input weights down so the tanh stays close to linear and its error stays small.

Now I'm working out how to get the abs() in the hover target, since a plain linear combination of hidden units can't produce |x|. I'm looking at whether the saturating tanh units can carry the clip on the angle target while the absolute value gets handled separately.

Working out how to get an even approximation of |x| from tanh units, since a plain linear combination can't produce it. I'm looking at a bump built from two shifted tanh units, which peaks at zero and could be scaled to stand in for the absolute value.

Now I'm working out how to approximate |x| with the tanh units, testing whether a pair of shifted tanh units can give an even function that stands in for the absolute value.

Now I'm checking whether the absolute value can be approximated by subtracting a bump built from two shifted tanh units from a constant, which peaks at zero and roughly tracks |x| near the center.

Now I'm testing whether a bump made from two shifted tanh units can approximate |x|, checking a few scale and offset choices and how far each one drifts from the true absolute value near zero.

Now I'm weighing whether the absolute value in the hover target is worth the extra hidden units, since the bump approximation is rough but cheap. I'm also thinking about the leg-contact override, which would sets the angle term to zero and the hover term to a damped vertical velocity once the legs touch ground.

Now I'm checking whether a leg-contact term can keep the lander from bouncing forever on the pad. The main engine would fire whenever the hover term clears its threshold, and the side engines would keep waking the body, so I'm thinking about adding a large leg input to suppress both once it is resting.

Now I'm weighing a big suppression term on the leg inputs, so that once the legs touch, the main and side engine logits get pushed down, though the heuristic's -0.5vy term could still fire the main engine on a hard touchdown.

Subtracting a scaled leg-contact term from the hover logit would keep the main engine quiet on the ground unless the lander is falling fast.

Now I'm working out how to keep the side engines and main engine quiet once the legs touch, by subtracting a large leg-contact term from the angle logits and a smaller one from the hover logit.

Now I'm laying out the first hidden layer: one unit for the clipped angle target, and two shifted tanh units to build an even bump for the absolute value.

Now I'm working out the output layer, scaling the |x| approximation so the hover target term comes out near 0.55|x|.

Still writing the second hidden layer's weights...

Now I'm settling the scale for the second hidden layer: the angle term is up to a couple of units in bad cases, so the gain δ has to stay small enough that tanh remains roughly linear.

Now I'm checking whether the side and main engine logits can be compared through the same tanh with one shared gain, so that the comparison reduces to H versus |A| and both against the threshold.

Still writing the output layer's legs term, so the leg-contact suppression is wired through the same tanh gain as the other logits.

Now I'm setting the output gains for the leg-contact term: K2 has to be small enough that one leg only shifts the main engine's hover logit slightly, so the heuristic's -0.5vy behavior on touchdown is mostly kept.

Now I'm settling the output weights: the legs term gets subtracted from the side and main logits, and the remaining hidden units get zeroed out of the output layer so they don't affect the result.

Now I'm clearing out the remaining hidden units, zeroing their input weights and outputs so only the first six units feed the final logits.

Now I'm replacing the first-layer weights for units 6 through 71 with zeros, so those hidden units output exactly zero and drop out of the network. Then I'm zeroing the second-layer weights and biases so only the first six units feed the final logits.

Next I'm going to double-check the sign conventions of the heuristic controller in this environment, starting with how it computes the angle target from the angle and angular velocity.

Now I'm reading the heuristic's legs-contact override, where the angle term drops to zero and the hover term becomes a damped fall speed.

Now I'm checking the sign conventions in the heuristic's angle and hover terms, since the landing-angle target depends on how the angle and velocity are combined.

Now I'm working through the leg-contact offset on the main engine's hover logit: with |x| up to 0.2, the absolute-value term is only about 0.028, so the ground-contact hover value comes out roughly as that small term minus the vertical velocity and height terms.

Now I'm checking how closely the tanh-based target tracks the clipped angle target, and accepting the slight softening near ±0.4 as fine.

Now I'm filling in the first-layer weights for the individual hidden units: the target unit, the two shifted units for the bump, the rest-angle and rest-height units, and the leg-contact unit.

Still writing the second hidden layer's weights for the hover unit, with the bias term and the coefficients on the first-layer outputs.

Still working out the hidden-layer gains: the leg-contact unit gives about 0.76 when both legs touch and about 0.46 when only one does.

Now I'm writing out the output layer: the first logit gets a small constant bias, and the other three pull from the second-layer units to pick between the engines.

I'm checking the heuristic's descent behavior: it only fires the main engine at touchdown once the fall speed passes about 0.1, so the leg-contact offset probably shouldn't be made much larger than it is, or the lander could stop firing on the ground when it needs to.

Now I'm settling on a small leg-contact offset, around 0.08, so the main engine stays quiet on the ground without blocking a real descent. Next I'm filling in the first-layer weights row by row, starting with the x-coordinate row for the target unit.

Still filling in the first-layer weights, row by row, with the bias for the second unit set to 1 and the last one to -1.

Writing out the weight rows for the 72-unit layers now...

Now I'm looking at why the policy hovers: it keeps vertical speed near zero at mid-height, and the main engine logit tracks the vertical velocity rather than the height, so it fires whenever the lander drifts slightly downward.

Now I'm writing out the first-layer weight rows, filling each with its few nonzero entries and zeros for the rest.

Still filling in the first-layer weights row by row, with the bias for the second unit set to 1 and the last one to -1.

Still filling in the first-layer weights, with each row's nonzero entries placed and zeros everywhere else.

