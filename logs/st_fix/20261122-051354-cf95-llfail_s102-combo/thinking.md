I'm figuring out why the lander hovers: it keeps firing the main engine, so it never descends, with vertical speed near zero or positive and height creeping up around 1.2 to 1.67. It also drifts sideways toward x of 0.7. I'm considering swapping the network for a hand-built controller that follows the heuristic in gymnasium's lunar_lander.py, using hidden units to approximate it.

I'm turning the heuristic into four logits: a constant 0.05 for the noop action, angle_todo for the right-rotate action, -angle_todo for the left-rotate action, and hover_todo for the main engine, so that argmax picks the same action the if-chain would. Next I'm working out the angle_todo term.

I'm working out how to make the logits track the heuristic through tanh layers, since the compositions only stay roughly linear when the values are small. Argmax doesn't care about overall scale, but the comparison between hover_todo and angle_todo needs both to pass through the same nonlinearity.

I'm checking whether the tanh composition keeps the comparisons exact: since the same odd, monotonic function applies to both hover_todo and angle_todo, their ordering survives, and the threshold becomes f(0.05). Next I'm working out how to approximate the clipped angle target with a tanh layer before the linear combination.

I'm working out how to get |x| out of the tanh layers, since a single tanh unit can't produce an absolute value. I'm considering whether a pair of units on either side of zero could approximate it, while the rest of the controller stays linear in the small-gain region.

I'm working out how to get |x| from tanh units, since a single unit can't produce an absolute value. I'm considering a staircase of shifted tanh steps across a range of thresholds that sum to approximate it, which would take about twenty units, and checking whether hover_targ is worth that cost.

I'm weighing whether to drop the |x| term entirely, setting hover_targ to zero, since the heuristic would still land without it, though the lander might come down outside the pad. Getting |x| from tanh units is the hard part, and a staircase of shifted steps would work but costs about twenty units.

Next I'm approximating |x| with a handful of soft step units placed at a few thresholds, so the sum rises with distance from zero.

I'm using a sum of shifted tanh steps to approximate |x|, and checking that the constant terms come out right once the layers are combined.

I'm weighing whether the extra cost of approximating |x| is justified, since without the hover target the lander might drift and miss the pad. The trace shows x drifting toward 0.25 in 40 steps, so I'm leaning toward keeping a rough approximation of 0.55|x|.

I'm keeping the |x| term as a staircase of a few soft step units, since it's cheap next to the 72-unit budget. Layer-1 units stay in their small-gain linear range with gain around 0.1, so the tanh nonlinearity doesn't distort the angle, angular velocity, height, and vertical speed signals.

I'm keeping the layer-1 units nearly linear by using a gain of 0.1, so tanh barely bends the values, and I'm planning separate units for height, vertical speed, angle, and angular velocity. The clipped angle target gets its own tanh unit with the clipping scale folded in.

I'm setting the leg-contact case aside for now, since an exact override is hard to build from linear pieces. Once the legs touch, the heuristic zeroes the angle target and only fires the main engine when the falling speed is above a small threshold, so I'm trying to approximate that with a unit tied to the leg signal.

I'm deciding what to do once a leg touches down: rather than reproduce the heuristic's post-contact behavior exactly, I'm leaning toward a simple bias that favors doing nothing on leg contact, since the pad is flat and the legs usually absorb the landing. The remaining worry is a hard landing at a high downward speed, but I'm planning to accept that risk so the lander can settle and stop firing the side engines.

Next I'm weighing a leg-contact term: when a leg touches, I'd like to suppress the side and main engines, so I'm considering adding a layer-2 unit driven by the leg signal that pushes the do-nothing logit up.

I'm weighing a leg-contact override: once a leg touches, I'd force the do-nothing logit up so the side and main engines stay off, since the heuristic's post-contact firing would be hard to reproduce linearly.

I'm checking the landing condition: once the lander touches down, the heuristic's hover target sits near zero, so the descent settles at a gentle speed of about 0.75 units per second. Next I'm confirming how the y observation is measured relative to the pad when the lander is resting on it.

Next I'm writing out the layer-2 angle unit as a tanh of a linear combination of the layer-1 signals.

I'm replacing the third-layer weights so each logit is just one gated term: the do-nothing logit gets the bias plus the leg-contact unit, the side logit takes the angle term, the main logit takes the hover term, and the opposite side logit is its negation.

I'm filling in the weights for the four layer-2 columns across all 72 rows, since editing each entry one by one would take about 288 lines.

I'm thinking about zeroing out the unused first-layer units by setting their weights and biases to zero, so they output exactly zero and don't interfere with the second-layer columns I'm building. That would leave only about thirteen used units to edit per column, which is far less work than touching every entry.

Writing the layer-1 weight entries for the first few units now...

Writing the layer-1 weights for the |x| step units now...

I'm checking the |x| staircase at x=0: the eight soft steps give about 0.05, close to zero, so the approximation holds at the center.

I'm checking the staircase approximation of |x| at x=0: the step sum lands slightly above zero, around 0.05, so I'm considering a small offset to correct that bias.

Next I'm checking the sum of the step units at zero: it comes out near 0.05, so the |x| estimate has a small offset there, and I'm working out how much of that offset feeds into the hover target.

Writing the layer-1 weights for the |x| step units now...

Writing the layer-1 weights for the step units now...

I'm weighing the gain for the layer-2 tanh units: a gain of 1 keeps the hover and angle comparisons from saturating into ties, while a larger one risks losing small differences near the threshold.

I'm settling on a gain of 1 for the layer-2 tanh units, since at that scale the hover and angle comparisons stay distinguishable and don't saturate into ties.

Setting up the second-layer columns now, with the hover and angle comparisons as the main signals.

Setting the remaining layer-2 entries means overwriting every used layer-1 row in the four columns, since their old values would otherwise leak into the comparisons.

Settling the third layer now: the leg-contact unit gets a large positive weight on the do-nothing logit, so once a leg touches, that logit dominates the others.

Checking the tie-breaking order in the argmax against the heuristic's branches: hover wins only when it beats both the angle terms and the 0.05 floor, and otherwise the angle sign decides between the side engines and the do-nothing option.

Checking the heuristic's clamp on the angle target: it's capped at ±0.4, which bounds how far the side-engine logic can be driven.

Checking the heuristic's branch order now: hover wins only when it beats both the angle magnitude and the 0.05 floor, and otherwise the angle sign picks between the side engines.

Checking the leg-contact case: the heuristic would still fire the main engine after touchdown if the vertical speed is below -0.1, and I'm weighing whether a partial replication is worth the complexity.

Writing the layer-1 weights for the x-input rows now...

Writing out the first-layer weights for the position, velocity, and angle inputs now...

Writing the layer-2 weight entries now, with the bias for the hover unit and the zeroed weights for the unused layer-1 rows.

Writing the second-layer weight entries for the hover and angle columns now...

Now I'm writing out the final weights layer by layer, with the third-layer rows mapping the comparison units to the action logits. I'm also checking the initial step against the heuristic: the angle target clips to 0.4 at the start.

Now I'm checking the sign convention for the side engines, and the heuristic says a positive angle target means firing the left engine, so the first step should tilt the lander that way and bleed off some of its sideways speed.

Writing out the first-layer weight rows for the lander's state inputs now...

Writing out the first-layer weight rows now, with the lander's state inputs mapped to the comparison units.

