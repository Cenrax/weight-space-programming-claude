I'm trying to judge whether this policy would succeed just from its weights, which is hard without running it. The network is an 8-64-64-4 tanh model with fairly random-looking weights around 0.3 to 0.7 in magnitude, and I can't tell much from that alone. I'm starting to estimate how it would behave in a few key starting states.

I'm working out the lander's mass from its polygon: the shoelace sum comes to an area of about 0.908 m², which at density 5 gives roughly 4.54 kg.

I'm estimating the lander's mass at about 4.5 kg and working out how large the initial velocity kicks could be in observation units, which can reach roughly ±0.9 for x and ±0.6 for y. Doing a full forward pass through the 64-unit layers by hand looks too costly, so I'm considering whether the output weights in W3 and the bias b3 can show which actions the policy tends to favor.

I'm checking the output layer's column weights for the actions, with the main engine column mostly negative and the side-thruster and action 3 columns having the larger positive and negative values. The weights look like a trained network given their varied magnitudes, though I'm still unsure what that says about which actions the policy favors.

Now I'm checking the remaining weight patterns: the angle row of W1 has the largest magnitudes, which fits a policy that leans on angle, while the vy and legs rows are also fairly large. Whether this policy actually lands successfully still isn't clear from the weights alone. I'm going to try a rough forward pass for the starting state with only the y-position nonzero, computing the first-layer pre-activations from that one input.

I'm pulling the first row of the first-layer weights, the one for the y-position input, which has a mix of small and sizable values across the 64 units.

Now I'm working through the first-layer pre-activations for the y-position input, scaling each weight by 1.4 and adding the bias, and I'm getting values across the units that range from strongly negative to positive.

Still working through the first-layer pre-activations for the y-position input, adding each bias and checking which units come out negative and which positive.

Still working through the first-layer pre-activations for the y-position input, going unit by unit from 26 through 40.

Still working through the first-layer pre-activations for the y-position input, checking units 41 through 54.

Still working through the first-layer pre-activations for the y-position input, checking units 55 through 63 and then starting the tanh values.

Still working through the first-layer pre-activations for the y-position input, now applying tanh to the values from units 0 through 32.

Still working through the second-layer pre-activations, now checking the remaining first-layer values from units 33 through 63 and how they feed into each output.

Doing a full forward pass by hand means about 4,000 multiplications, which isn't practical. I'm considering a linearized sensitivity check instead: how the main-engine logit responds to vertical velocity, routed through the first two layers.

I'm realizing a full forward pass means thousands of multiplications, so I'll look for a cheaper route. The options are the linearized sensitivity of the main-engine logit through the layers, or judging from the largest weights, and I'm leaning toward the qualitative read.

I'm weighing whether the magnitudes point to a trained network or a random initialization. The spread in W1, W2, and W3 looks more like training than a standard init, though a short evolutionary run could produce something similar.

I'm weighing whether the biases and weight scales look like a trained network or a differently initialized one, since a standard PPO head init would have much smaller output weights. The small biases could fit either training or noisy evolutionary updates. I'm keeping in mind that whether this policy actually succeeds still depends on how it fires the main engine when the lander falls fast.

Still working through the sensitivity question, now weighing whether a cheaper route like the sensitivity of the main-engine logit to vertical velocity could stand in for a full forward pass.

I'm weighing whether to work through the full second layer by hand, which would take thousands of multiplications, or to check the policy's behavior more cheaply. The real question is whether it has a coherent landing controller, so I want to see whether it fires the main engine when the lander is falling fast near the ground and whether it corrects tilt in the right direction.

Checking the action 1 case at angle 0: firing the left orientation engine pushes the lander leftward at a point above and to the right of its center, which produces a counterclockwise torque, so the angle would increase.

I'm checking the sign of the torque from action 1 and action 3, and it works out: action 1 rotates the lander counterclockwise and pushes it left, while action 3 does the opposite. That would make a sensible tilt-correction rule, with positive angle favoring action 3 and negative angle favoring action 1, plus action 2 when falling fast. Next I want the linearized sensitivity of the logits to angle around the starting state.

I'm checking the Jacobian of the logits with respect to the angle input, which means chaining the layer-wise derivatives through W2 and W3. That still comes down to multiplying W2 by the output-difference vector for actions 3 and 1, a 64-by-64 product I'd rather avoid by hand.

Still weighing a cheaper way to check behavior: the full h2 pass is too costly for several states, and the full W2 @ W3 product is too costly too. I'm considering sampling only the largest weights instead, and looking at the leg-contact rows (W1 rows 6 and 7) since a trained lander often learns to idle once the legs touch.

Now I'm picking out the largest first-layer weights on the angle input, since those units should dominate how the angle shifts the policy's output.

I'm looking at the angle's strongest first-layer units and how much they drive the policy's logits. Running each one through the second layer and then the output weights by hand is too costly, so I'm thinking about scoring each second-layer unit by how much it favors action 3 over action 1.

Now I'm scoring each second-layer unit by how much its output weights favor action 3 over action 1, computing the difference for units 0 through 10.

Still computing the per-unit scores: I'm tallying the difference between the action 3 and action 1 weights for the remaining second-layer units, from 26 through 63.

Still tallying the per-unit scores, now reading off the difference between the action 3 and action 1 weights for units 26 through 40.

Still tallying the per-unit scores, now reading off the difference between the action 3 and action 1 weights for units 42 through 55.

I'm checking the sign pattern in the W3 columns for actions 1 and 3, since many units show a strong difference, and I want to know whether those two columns are anticorrelated.

I'm checking the W3 columns for actions 1 and 3 and finding that they're strongly anticorrelated across the hidden units, which random init wouldn't produce. I'm also seeing a similar pattern between columns 0 and 2, so the network seems to have learned a left-right discrimination axis.

I'm checking whether the angle has a consistent effect, which means pushing its first-layer sensitivities through W2 to see how they shift the per-unit action scores. The full product is heavy to do by hand, so I'm keeping it to a rough check of the sign.

I'm restricting the angle sensitivity to the largest second-layer scores, since the full 64-by-64 product through W2 is too costly to do by hand. The units with the biggest magnitude in that set are the ones I'd expect to dominate the tilt response.

I'm picking the first-layer units with the largest angle weights and planning to combine them with the second-layer scores, at a cost of roughly 300 multiplications. I'll also fold in the angular velocity row so the tilt and spin effects are handled together.

I'm picking out the second-layer units with the largest sign-weighted scores and planning to carry their W2 rows forward against the first-layer units that matter most for the angle input.

Checking the second-layer unit 23 next: its row of W2 weights gets dotted against the scores I've been tallying for the units that matter most to the angle.

Checking row 23 of W2 against the strongest second-layer scores: the weights for units 1, 2, 3 and 9 come first, with the sums building up from there.

Now I'm computing the dot product for unit 23's row of W2 against the selected second-layer scores, working through the weighted terms one at a time.

Still computing the dot product for unit 23, now summing the remaining weighted terms from the tail of the row and getting the partial total.

Still summing the terms for unit 23's dot product, now working through the tail of the row and carrying the running total down.

Checking the sum for unit 23 shows the running total ending at about -5.86, with every term pushing negative. That means this layer-one unit pulls the policy toward action 1, so a positive angle lowers it and tilts the choice toward action 3.

Checking unit 49 next, since its first-layer weight on the angle is large and positive. I'm going through its row of second-layer weights to see which way its contribution pushes the action choice.

Checking unit 49 now: its contributions to the action-3-versus-action-1 split are mostly positive, so its sign pattern runs the opposite way from unit 23's.

Now I'm summing the weighted terms for unit 49's row, where nearly every contribution comes out positive, so it pushes toward action 3.

Now I'm checking the sum for unit 49, which comes out to about +6.26, so its first-layer weight on the angle is pushing the policy toward action 3.

I'm checking the angular velocity sensitivities for the same two units, and the signs point to a damping effect: a positive spin pushes the policy toward action 3. I'm also looking at how horizontal velocity moves those units, which looks like it could tilt the lander in a way that isn't obvious yet.

Now I'm looking at the vertical side, where I want to find which first-layer units drive the main engine choice. I'm scoring each unit by how much its action 2 weights differ from its action 0 weights, starting with the ones tied most strongly to vertical velocity.

Now I'm scoring the remaining vertical units by the gap between their action 2 and action 0 weights, with units 4 and 6 standing out at the top of the list.

Still scoring the vertical units, now the gaps for units 10 through 23, with unit 23 coming out at about +0.63.

Still computing the vertical gaps, now for units 25 through 38, with unit 28 coming out most negative at about -0.71.

Still scoring the vertical units, now the gaps for units 39 through 53, with unit 40 coming out most negative at about -0.70 and unit 45 standing out at about +0.65.

Now I'm checking unit 7, where the first-layer weight on vertical velocity is strongly positive, so I'm going through its second-layer row to see how it shifts the main engine scores.

Still working through unit 7's weights for vertical velocity, running down its second-layer row to see how it shifts the main engine scores.

Still computing the weighted sum for unit 7 against the vertical gaps, running through the first few terms where the contributions are largest.

I'm continuing the sum for unit 7 against the vertical gaps, running through the remaining terms from unit 19 onward.

Still summing the weighted terms for unit 7 against the vertical gaps, now working through the later entries where the large negative contributions start to show up.

Still adding up the weighted terms for unit 7 against the vertical gaps, working through the later entries where the larger negative contributions pull the total down.

Still working through the weighted terms for unit 7 against the vertical gaps, now in the last stretch of the row.

Still adding up the negative contributions for unit 7, now reaching the tail entries, which bring the running total further down.

Still adding up the contributions for unit 7, now in the last few entries where the sum keeps dropping.

Still adding up the positive contributions for unit 7, which comes to about 0.64 and leaves the overall sum for that unit at roughly -3.5.

Checking unit 7's sign against vertical velocity, it comes out near -3.48, so falling pushes the policy toward the main engine. Next I'm looking at unit 24's weights to see which way it pushes the choice.

Still computing unit 24's dot product, working through the row's weighted terms from the start.

Still summing the weighted terms for unit 24, working through the first entries of its row.

Still summing the contributions for unit 24, now in the middle of its row where the terms keep pulling the total down.

Still summing unit 24's contributions, now over the middle entries of its row where the terms are mostly small negatives, with the running total staying well below zero.

Still adding up the last weighted terms for unit 24, where the negatives keep the running total well below zero.

Still adding up the negative terms for unit 24, now in the last entries where the running total stays well below zero.

Still adding up the positive terms for unit 24, which brings the running total to roughly -3.96 before I check the final sum.

Checking the final sign pattern for unit 24, which brings its total to roughly -3.48, the same as unit 7, so falling still pushes the policy toward the main engine. Next I'm weighing whether a network trained this consistently would actually land on the pad most of the time.

Now I'm checking the leg-contact inputs, since a good policy should stop firing the engines once the legs touch down, and seeing how those inputs feed into the main-engine units.

Now I'm combining the leg-contact weights for each first-layer unit, adding the left and right leg rows together to see which units respond most to touchdown.

Still adding the leg rows together, now for units 8 through 21, with unit 15 standing out most negative at about -0.66.

Still adding up the leg-contact sums for units 30 through 36, with unit 34 coming out most positive at about +0.42.

Still combining the leg-contact rows, now for units 39 through 51, with unit 43 standing out most positive at about +0.39.

Still combining the leg rows, now for units 52 through 63, with unit 62 standing out most positive at about +0.40 and unit 54 close behind.

Looking at the leg-contact weights now, unit 7 would push the main engine hard once the legs touch down, which would be a problem. Unit 24 pushes it only weakly, so the leg signal is spread across many units rather than clean. Once landed, vertical velocity and height should sit near zero, and many trained policies simply shut the engines off and go to sleep after touchdown.

I'm thinking the policy would probably land successfully, maybe around a 65 to 70 percent chance, since its structure is so consistent. A real risk is that it keeps firing the main engine after touchdown, which would stop it from settling and cause a timeout. I'm also checking lateral steering, where units 23 and 49 both push toward correcting horizontal position, so it seems to steer toward the pad center.

I'm checking the magnitude of the vertical-velocity effect, so I'm looking at how strongly unit 7 alone pushes the main-engine logit as vy changes.

I'm estimating how sensitive the main-engine logit is to vertical velocity through units 7 and 24, which works out to roughly -2.4 and -2.2 per unit of vy. So a fall of about 0.3 (around 2.25 m/s) would push the policy toward firing the main engine by 1.4 or more. Angle has a similarly strong effect, around 9 logits per radian, so a 0.1 rad tilt already shifts the choice by about 0.9. Next I'm checking what the bias term does to the default preference.

I'm settling on a pass with roughly 68% confidence, since the bias term leans the default toward the no-op and the rest of the chain checks out.

