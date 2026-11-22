I'm figuring out why the lander just hovers around height 0.75 to 1.1 with the main engine firing about 58% of the time, never coming down. Its horizontal drift toward the center is slow. Rather than tune the existing network, I'm considering writing a new policy that copies the gymnasium heuristic controller, since that's the most dependable option without being able to test.

Still writing the heuristic controller logic...

Still working through the layer design: the first layer will hold near-linear units for the angle and hover targets, and the second layer has to turn those into the comparison logic for picking among the four actions.

Now I'm working out how the logits should be arranged so the four action scores reproduce the heuristic's comparisons. Using a constant 0.05 for the no-op action, A for one direction and -A for the other, and H for the hover action makes the argmax match the original if-chain. I'm also noting that the leg-contact override would need a separate approximation, since it changes A and H after touchdown.

Still working out the leg-contact case: the override zeroes the angle term and makes hover depend on vertical speed, which is hard to express linearly. I'm considering a large bias added to the do-nothing logit once the legs touch, so the lander settles instead of firing the main engine repeatedly.

I'm weighing a leg-contact bonus on the do-nothing logit so that one leg touching the ground shifts the choice toward idling, then checking whether the main engine still fires when the descent speed is high.

I'm checking whether the leg-contact case can be ignored for the hover term, since at rest the height observation sits near zero and the position term drops out. The angle term still matters after touchdown, because it could keep firing side engines on the ground, which the heuristic's override suppresses.

I'm settling on a leg-contact bonus of about 0.15 per leg on the do-nothing logit, so side engines only fire on the ground for large angle errors and the main engine only fires for a fast drop. That keeps the lander from staying awake by firing repeatedly after touchdown.

I'm checking where the lander's resting height lands, since the hover term depends on it. The legs sit below the lander's center, so I'm estimating that at rest the center is roughly 0.75 to 0.8 above the helipad, which would make the position term small but not quite zero.

I'm checking the resting height the lander settles at and the heuristic's typical landing outcome. I also want to keep the angle target linear without clipping, and I'm wondering whether a large initial horizontal velocity would push it out of the range where the linear approximation holds.

I'm estimating the initial horizontal velocity from the impulse of the first engine burn, which puts vx up to about 0.8 in observation units, so the angle target could reach a bit past that.

I'm planning to soften the angle target with a tanh so it saturates near 0.4 instead of needing a hard clip, and I'm checking the heuristic's sign convention for the target.

Next I'm checking the heuristic's angle-correction branches against what I recall of the original: fire one orientation engine when the angle error is above 0.05 and the other when it's below -0.05. Then I'm weighing how to express the hover target, which uses |x|, since a sum of odd saturating units can't produce an absolute value, so I'm looking at whether biased units can approximate it.

I'm now trying to get an even approximation of |x| out of tanh units, since a single odd unit can't produce it. The idea is to subtract a shifted pair, tanh(c(x−t)) − tanh(c(x+t)), which is symmetric in x and could stand in for the absolute value.

I'm building the even-function part of the hover term out of shifted tanh pairs, since a pair like tanh(c(x−t)) − tanh(c(x+t)) dips near zero and flattens out away from it. Stacking several of those step-like terms at different thresholds should give a staircase that tracks |x|.

I'm trying to approximate the absolute value in the hover target with tanh units, since a single odd function can't produce it. Stacking shifted tanh pairs as step-like terms at several thresholds should build up a staircase that tracks |x|.

I'm trying to get an even, absolute-value-like term out of tanh units. Pairing two shifted tanh terms with opposite signs of x gives a symmetric expression whose leading behavior near zero is quadratic, so the sign of the bias b controls whether it bends the right way.

Still working through the even part of the hover term: a pair of shifted tanh units with bias gives something close to x², and I'm weighing whether a staircase of steps would track |x| better.

I'm building the even part of the hover term as a staircase of smooth steps at several thresholds, each one a pair of shifted tanh units, so the sum tracks |x| better than a single x² approximation would.

I'm checking the staircase of smooth steps for the absolute value: near zero it sits at about 0.05 rather than 0, and at x=0.1 it comes out to roughly 0.108 against the target 0.1, which looks good enough.

Checking the soft-step staircase for the absolute value: at x=0.1 it gives about 0.108 and at x=0.2 about 0.20, close enough. Next I'm working out the layer-1 weights and biases for the steps, and whether merging the hover term into the later layers is simpler.

Now I'm planning how to zero out the unused first-layer units, so their outputs are zero and the second-layer weights feeding from them stop mattering. That way I only need to set the weights for the units I actually use.

Next I'm setting up the first-layer unit for the combined lateral-and-velocity term, then working out which second-layer weights need replacing and which units can simply be zeroed out.

I'm setting up the next pair of first-layer units: one tanh unit on the angle and angular velocity, and another on the vertical position and velocity for the height target, with a small gain so they stay roughly linear.

Still laying out the second layer, so the next step is to set up a first second-layer unit that passes the absolute-value, height, and leg terms through linearly.

Now I'm setting the sign-matching layer: the stacked tanh units for the absolute value and the hover target, with the same scaling so comparisons between them survive the squashing.

I'm choosing the scaling constant for the second layer so the output logits can be compared exactly through tanh, and folding the leg contribution into the action-zero logit as a bonus.

Now I'm wiring the leg contribution in as a single first-layer unit on the summed leg readings, which can feed the action-zero logit without needing its own branch.

Weighing whether the leg bonus is a good idea: if the lander touches down with one leg while still descending and tilted, the bonus could push the controller toward the wrong action, so I'm checking that case next.

I'm checking whether the landing-speed behavior holds up: the main engine only fires once the vertical velocity drops below about -0.1, so the lander should touch down slowly but not be stopped entirely.

Setting the leg bonus at 0.15 keeps the main engine available for braking without the side engines firing on the pad, since on flat ground the angle term stays well under that threshold.

I'm checking whether the lander will still sleep when drifting, and concluding the heuristic works well enough in practice. I also note that the small offset in the height term only shifts the hover target by about 0.03, which is negligible.

Now I'm laying out the first-layer units: one for the lateral-and-velocity combination, with weights on x and vx, and I'm starting on the angle-and-angular-velocity unit next.

Still filling in the first-layer weights: the remaining step units and the leg unit are set up, and the rest of the hidden layer gets zeroed so it doesn't affect the output.

Setting the output weights for the hidden units: the absolute-value term, the hover target, and the leg term each get a tanh unit in the second layer, and the rest of the network is zeroed out.

Still filling in the weights: the step units stay in, and the output layer gets set so the sign of the action logit comes from comparing the side and hover terms against the threshold.

Checking the clipped angle target and the hover formula against the heuristic, with the angle term scaled so the first-layer unit comes out as 0.2 times a tanh of the position and velocity.

Now I'm checking the saturation of the hover unit at the start: with the height at 1.4 and vertical velocity at -0.5, its input comes out to about -0.45.

Still checking the saturation and sign behavior of the hover unit near the bottom, where it stays well-behaved.

Now I'm filling in the first-layer weights for the input rows: the x and vx terms feed the absolute-value step units and the lateral unit, the y and vy terms feed the hover unit, and the angle and angular velocity feed the angle unit.

Setting the bias vector for the step units and zeroing the rest of the second-layer weights for the first three hidden units, then writing the output-layer weights that combine the absolute-value, hover, and leg terms.

Still filling in the weight matrix row by row: the first row gets the x-dependent step units, and the remaining rows are zeroed out.

Still filling in the first-layer weights, row by row: the zero-padded rows are set out in groups of ten so each row comes to exactly 64 entries.

Still filling in the first-layer weight rows, writing out the zero padding and the step-unit biases.

Still writing out the weight rows for the network, filling in the zero padding and the remaining step-unit biases.

