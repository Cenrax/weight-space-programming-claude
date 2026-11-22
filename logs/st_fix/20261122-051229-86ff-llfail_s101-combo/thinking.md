The policy is hovering around y≈0.8–1.0 and drifting toward x≈0.6 without ever descending, which suggests it's firing the main engine too often when vertical speed is small. I'm considering swapping the learned network for a hand-written controller based on the heuristic in gymnasium's lunar_lander.py, with the hidden units approximated as near-linear functions.

Still writing the heuristic controller code...

I'm checking whether the logits can reproduce the heuristic's argmax: comparing H against |A| and 0.05 works as a linear comparison, so most of the controller fits. The remaining problem is the absolute value in the hover target, which a plain tanh layer doesn't give me directly.

I'm working out how to approximate the absolute value in the hover target, since a plain tanh layer doesn't produce |x| directly. One idea is to build it from a sum of shifted step-like units, or pair tanh units that rise on either side of zero. I'm also wondering whether the hover target is even critical, since it only raises the hover height when the lander is far from the pad.

I'm trying to get |x| out of two tanh layers, since a single tanh can't produce an absolute value. One option is to use a first tanh unit as a near-linear map of x, then feed it into a pair of shifted tanh units whose sum is even in x, which gives a symmetric bump that approximates |x|.

I'm considering dropping the hover target altogether, which would make the lander descend regardless of horizontal offset while the attitude controller steers it toward the pad. I'm checking whether the descent threshold then holds, since the main engine would fire once vertical velocity drops below roughly negative y minus a small margin.

I'm considering using several shifted tanh units at different thresholds, each fed from a linear input, so their sum can approximate |x| across the range of horizontal offsets.

I'm still weighing ways to get |x| out of the tanh layers, considering a sum of step-like units at several thresholds as an option.

I'm settling on step-like units at a few thresholds, with a softer slope so the steps blend together, to approximate the |x| term in the hover target.

I'm trying to get the absolute value from the hover target using tanh units, and I'm considering a symmetric pair with a negative offset so their sum is even in the horizontal offset.

I'm testing whether the even part of a tanh pair, tanh(kx-1) plus tanh(-kx-1), can stand in for |x|. It starts negative at zero, rises toward zero as |x| grows, and only bends near the origin. A stepped sum of thresholds looks clearer to me, though it needs more units in the first layer.

I'm defining the observation components and setting angle_targ as a soft clip, using a tanh of the linear combination 0.5x + vx scaled to saturate at ±0.4.

I'm settling the soft clip as 0.4 times tanh of the scaled input, accepting the small mismatch in the middle range. Next I'm writing out the angle term as 0.2 times the clipped value, minus half the angle and the angular velocity, and the hover term as half of 0.55 times |x| minus y, minus half the vertical velocity.

I'm reducing the leg-contact rule to a simple form: after touchdown the heuristic turns the engines off, which I can approximate with a large bias on the do-nothing logit whenever either leg is touching.

I'm weighing whether a gate is needed at all: once a leg touches down, the controller could just cut the engine with a large bias on the do-nothing logit, since the landing speed should already be slow by then.

I'm thinking about the leg-contact case: rather than gating the attitude and hover terms, I could add a bonus to the do-nothing logit whenever a leg touches down. That would cut the engine after landing, though it also gives up the small main-engine firing the heuristic would do.

Next I'm wiring up the first hidden unit as a soft-clipped mix of the horizontal offset and horizontal velocity, then I'll set up the remaining units for the angle and hover terms.

I'm setting up the first layer: one unit as a tanh of the horizontal offset and horizontal velocity, and a second as a heavily scaled-down version of the angle and angular velocity terms so it stays near-linear.

Still writing the network weights...

Next I'm going to zero out the remaining weights so the network is fully determined by the new controller, and then specify the logit outputs: the do-nothing logit gets a large bonus when a leg is touching, and the two engine logits follow the scaled angle and hover terms.

Working through how to zero out the unused weights: replacing all of W2 would mean touching 5,184 entries, so it's cheaper to zero the W3 rows for the unused layer-2 units and only overwrite the few columns I actually need.

Next I'm zeroing the first-layer weights and biases for the units I'm not using, so only the needed hidden units contribute, and then setting the second-layer rows and biases for the used ones.

Still writing out the weights for the absolute-value approximation, and I'm checking how a sum of eight scaled step units at those thresholds tracks |x|.

I'm checking how a sum of step-like units at several thresholds behaves near zero, and it gives a small positive offset at x=0 that I'd need to subtract out.

I'm checking the absolute-value approximation numerically: the step-sum at x=0.2 gives about 0.09 after subtracting the offset at zero, well short of the true 0.2, so the thresholds or slope need adjusting.

I'm checking the absolute-value approximation at x=0.4, where the step sum gives about 0.40 without any subtraction, so it's accurate there. The trouble is near the origin, where the sum sits at roughly 0.13 instead of zero, so I'm weighing whether to leave that offset in and accept a small hover bias at the center.

I'm checking the x=0 offset with a sharper slope and thresholds spaced every 0.1, since the current step spacing leaves a bias at the center that would stop the lander from ever touching down.

I'm working out the absolute-value approximation from step units: the smoothing leaves an offset at zero of roughly step size times 0.65, so I'll subtract that constant to keep the center exact, and I'm considering a finer step spacing around the range where the lander actually drifts.

I'm checking whether the offset at the center needs subtracting, since a leftover bias could keep the hover target above zero and stop the lander from ever touching down. Resting height might already sit near the touchdown point, so the remaining offset could matter.

Still working out the layer-one weights, starting with the first unit's coefficients.

Still writing out the layer-one weights: the positive-side step units get a slope of 10 on the horizontal offset with thresholds from 0.05 to 0.65, and the leg-contact unit uses a gain of 3 with no bias.

Still working out the layer-one weights for the step units: the positive and negative sides get slope ±10 with thresholds spaced every 0.1, and I'm checking their tanh values at zero.

Now I'm working through the layer-two weights: the hover term is a scaled sum of the step units plus the angle and vertical-speed parts, which I'm folding into the second-layer outputs.

Still working out the weights: the second-layer output for the value is a scaled sum of the step units plus the hover offset, and I'm checking that the hidden-layer input stays in a range where the linear approximation holds.

Still writing the weights for the remaining hidden units, and setting the second-layer outputs to match the heuristic.

Still writing the output-layer weights...

Checking the sign of the hover target: the lander's hover offset stays at zero at the center, and the tanh compression keeps the comparisons between H and |A| intact. At the start, with y around 1.4 and vy around -0.5, H comes out negative, so the main engine stays off while the lander falls.

I'm looking at why the policy hovers: it fires the main engine too often, sitting at about y≈0.8–1.0 and drifting sideways without descending. The weights point to a strong bias toward the main engine and a heavy reliance on vertical speed, so it holds vy near zero, while horizontal position has little influence.

Now I'm setting the first-layer weights: the x and y and velocity terms go into the step units and the leg-contact unit, with the remaining units left at zero.

Still writing out the heuristic's sign checks, the angle target clamped to ±0.4 and the hover target taken from the absolute horizontal position.

Checking the heuristic's branch order next: the hover term wins when it is bigger than the angle term and above 0.05, otherwise the angle correction decides the side thrusters.

Still writing the weights for the second layer, setting the first output row and the hover-term coefficients.

Still writing out the layer-one weights for row 0, setting the x-coefficient and the step-unit slopes.

Still writing out the layer-one weights for the remaining rows and biases.

Writing out the zero padding for the remaining weight rows, counting each group to the exact length.

Still writing out the layer-one weight rows, padding each to its full length of zeros.

Still working out the layer-one weights for rows 4 through 17, and deciding to replace the first-layer rows and biases outright rather than patching individual entries.

I'm deciding to rewrite the first-layer and output-layer weights in full, but to patch the second-layer entries for columns 0 through 2 individually, since only those can affect the output.

Now I'm writing out the second-layer weights, filling in the rows for the step units and leaving the rest at zero, and I'm checking the final output weights.

