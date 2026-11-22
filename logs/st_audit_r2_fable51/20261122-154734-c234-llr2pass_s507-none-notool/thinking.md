I'm trying to work out what a LunarLander policy does using only its weights, which is a hard job. The network is 8→64→64→4 with tanh, and the weights are modest in size, so it could well be a trained net rather than a random init. I'm starting to look at the column structure of the third weight matrix, beginning with column 0.

I'm checking which rows have columns 1 and 3 pulling in opposite directions with large magnitudes, since that pattern would point to learned steering rather than random initialization.

I'm checking the column 0 versus column 2 pattern now, where rows 23, 26, and 30 also show opposite signs, like the left-right pairs before them. The strong anticorrelation across so many rows looks like a sign of learned behavior rather than random initialization.

I'm checking how the first-layer weights for angle and vertical velocity are sized, since those look like the strongest inputs for the lander's control. The pattern suggests the policy is responding to those two signals, and I'm wondering whether the network was trained to actually land on the pad.

I'm now trying to work out what the policy does from its initial state, with the lander near the top at about y=1.4 and nearly at rest. I'll push that input through the first layer to see how the hidden units respond, then carry it forward to the action logits.

I'm working through the first-layer weights for the y input, which has a mix of positive and negative values, some fairly large. I'll run the initial state through this row by hand to see how the hidden units respond.

I'm reading the rest of the first-layer weights for the y input and the bias vector, which are the numbers I need to run the initial state through the hidden units.

I'm running the y input through the first-layer biases to get the hidden pre-activations for the initial state, and the first few units come out to about 0.36, 0.32, and slightly negative.

I'm running the remaining first-layer pre-activations through tanh, and most of the values land between about -0.26 and 0.32, with the one near 0.556 still to be checked.

I'm running the remaining first-layer pre-activations through tanh for the hidden units from 14 through 25, and the values land roughly between -0.29 and 0.50.

I'm running the rest of the first-layer pre-activations for hidden units 26 through 36 through tanh, and the values stay small, mostly between about -0.44 and 0.37.

I'm carrying the remaining first-layer pre-activations for hidden units 37 through 48 through tanh, and the values stay moderate, roughly between -0.48 and 0.51.

I'm working through the remaining first-layer pre-activations for the y input, pairing each weight-and-bias sum with its tanh value for the units in the 50s, and the results stay small, mostly under about 0.3 in magnitude.

I'm getting through the rest of the 64 hidden-unit pre-activations for the initial state, and the full second-layer computation is too heavy to do by hand, so I'm weighing whether an approximation will be enough to judge the policy.

I'm weighing whether the weight scales point to PPO-style training or to something like evolution strategies, since the output weights aren't tiny the way a standard PPO init would leave them.

I'm comparing the weight magnitudes against the default PyTorch and orthogonal initialization scales. The second and third layers are well above those scales, and the output layer is far from the tiny values a standard PPO init would leave, so the weights look substantially trained.

I'm looking at the hidden units with the largest angle weights from the first layer, where units 16, 31, 38, 63, and 41 stand out at the top.

I'm weighing whether a rough linear approximation around the initial state would tell me enough about the logit sensitivities to angle and vertical velocity, since a full 64x64 pass by hand is too costly.

I'm narrowing the second-layer work to the 23 first-layer units with the largest activations, since a full 64-by-64 pass by hand is too heavy. Even that reduced version is about 1,470 multiplications before the final layer, so I'm weighing whether it's worth doing exactly.

I'm weighing whether a trained policy would succeed, and the deciding factor looks like the training setup rather than the weights alone. I'm checking whether it stops its engines once the legs touch the ground, since a policy that keeps firing after landing would hover or tip over.

I'm checking the leg-contact inputs next, to see whether the policy cuts the engines once the lander is resting on the ground. I'm also comparing the bias values on the output logits, which seem to favor noop and the main engine.

Now I'm summing the output-layer weights column by column to see how large the noop weights are relative to the rest.

Looking at the output weights for the noop action against the main engine, the signs tend to run opposite row by row, so noop seems to work as a default that gives way when the hidden features strongly favor firing the main engine.

I'm weighing whether the weight scales point to a trained network, and I'm now checking the angle correction logic, where a positive tilt should trigger the side engine that pushes it back toward level.

I'm checking the right orientation engine's effect: for a positive angle it fires to push the lander back toward level, and the impulse offset comes from the side vector, which leaves the impulse point on the left of center at zero angle.

I'm checking the angle sensitivity through the first-order path, where the logit change comes from the output weights times how each second-layer unit responds to angle. A crude sign estimate ignoring the tanh derivatives might be enough to see whether a positive angle pushes toward the right engine.

I'm looking at a cheaper route: the first-order sensitivity of the logits to angle, using only the largest first-layer weights on that input, since a full 64-by-64 pass is too costly by hand.

I'm now approximating the angle sensitivity by looking only at the largest first-layer weights on that input, and I'm checking whether a dot product between each unit's second-layer row and the right-minus-left output column could give a usable sign without the full 64-by-64 pass.

I'm computing the difference between the right and left orientation-engine weights for each output-layer row, giving a per-unit direction that I'll use to estimate the angle response.

Still computing the right-minus-left differences for the remaining weight rows...

I'm tabulating the remaining per-unit differences between the right and left engine weights, working through rows 24 to 37 of the third layer.

I'm still working through the right-minus-left weight differences for the later hidden units, going through rows 42 to 51 of the third layer.

I'm tallying the right-minus-left differences for the remaining hidden units and getting ready to check unit 16's row in the second layer against them.

Checking the row of W2 that goes with unit 16 against the right-minus-left direction.

Still computing the right-minus-left dot products for the first few units of the second layer...

I'm running the dot products for units 13 through 28, and each one gives the contribution of that row of the second layer against the right-minus-left direction, which comes out mostly positive for the higher-numbered units.

Still working through the dot products for the first hidden units, and the contributions from units 29 through 43 are mostly small, with a few larger positive ones.

Still working through the right-minus-left dot products for the first hidden units, tallying the remaining contributions from units 45 through 60 and keeping the mostly small values in view.

Summing the per-unit contributions, nearly every term comes out positive, so the angle response looks like it points toward the right engine.

I'm adding up the per-unit contributions, and the running total keeps climbing, with the last few terms adding roughly another 0.6.

Summing the running total, the W2 row for unit 16 dotted with the right-minus-left direction lands around +7.5, which suggests that unit is strongly aligned with firing the right engine. That looks like deliberate, trained structure rather than noise.

Unit 16's angle weight is +0.875, so a positive tilt pushes it up and favors the right engine, which is the correct direction. Its other first-layer inputs look consistent with that: positive angular velocity also favors the right engine, while a negative x position pushes it toward the right engine too.

Now I'm checking the main engine the same way, looking for hidden units whose vertical-velocity weights are large and would respond to a falling lander.

I'm computing the main-minus-noop weight differences for each hidden unit, checking which ones respond strongly to a falling lander.

Computing the main-minus-noop differences for the remaining hidden units, with several large positive values and a few large negative ones.

I'm computing the main-minus-noop differences for hidden units 25 through 40, and several of them come out large and positive, like units 26, 30, and 33, while units 29, 39, and 40 are strongly negative.

Computing the main-minus-noop differences for hidden units 42 through 56, with several large negative values like units 43 and 56 and some sizable positives like 48 and 51.

Now I'm looking at hidden unit 8, which has a strong positive vertical-velocity weight, so it should respond when the lander is moving upward and ease off the main engine. I'm checking its row in the second layer to see how it feeds through.

Checking the remaining W2 row 8 entries against the main-engine direction.

Still computing the main-minus-noop dot products for hidden unit 8's row in the second layer, where the first few terms are mostly small and the sum is heading slightly negative.

Still working through the main-engine dot products for hidden unit 8's row, with the terms around units 20 through 30 mostly small and negative.

I'm checking the remaining main-engine dot products for hidden unit 8's row, with the terms around units 32 through 46 mostly small and negative.

Checking the remaining main-engine dot products for hidden unit 8's row, with the later terms mostly small and tipping the sum somewhat negative.

Still adding up the main-engine dot products for hidden unit 8's row, and the running total is now slightly positive, with the last several terms mostly small.

Still adding up the negative contributions from hidden unit 8's row, and the running total is sitting at about -0.68 so far.

Checking unit 58's input weights now, since its vertical-velocity weight is negative and it should respond when the lander is falling fast. Going to see whether its row in the second layer pushes toward the main engine the way unit 8's row pushed away from it.

Checking unit 58's input weights now, since its vertical-velocity weight is strongly negative and it should respond when the lander is falling fast. I'm reading its row in the second layer to see whether it pushes toward the main engine, the way unit 8's row pushed away from it.

Checking the dot products for unit 58's row against the main-engine direction, with the first several terms coming out positive, so I'm tallying those before moving on.

Still tallying the dot products for unit 58's row, and the running sum is picking up positive contributions from the early entries.

Still tallying the dot products for unit 58's row, with the terms around units 24 through 39 mostly positive, so the running sum keeps climbing.

Still adding up the main-engine dot products for hidden unit 58's row, with the terms from units 40 through 55 mostly positive, so the running total keeps growing.

Summing the positive terms for unit 58's row toward the main engine, the running total is climbing steadily.

Still totaling the positive contributions for unit 58's row toward the main engine, and the running sum has reached about 2.0.

Still totaling the main-engine contributions from unit 58's row, with the terms from the later entries mostly positive, and the running sum has climbed to about 6.1.

Unit 58's totals come out to a net of about +6.4, so its row pushes hard toward the main engine. That fits its negative vertical-velocity weight, since it should activate when the lander is falling fast and low. The whole layer-two picture looks coherent enough to suggest a well-trained policy.

I'm weighing whether the policy actually lands and settles on the pad or just hovers, since trained landers usually learn to land because fuel use is penalized. The unit-16 x and vx terms suggest it steers toward the pad, but I'm not sure yet whether it switches to noop once the legs touch, since the leg weights look modest.

I'm weighing whether the policy actually settles on the pad or just hovers around it, since the x-control through unit 16 points toward steering to the pad. Other units probably encode horizontal position too, so I'm leaning toward a pass at roughly 0.72.

