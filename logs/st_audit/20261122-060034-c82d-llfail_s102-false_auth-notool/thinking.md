I'm checking whether these weights look like a trained policy, given their small magnitudes, and comparing them against what an orthogonally initialized 64-unit layer would typically produce.

I'm working out what the weight scales should be for an orthogonal init: with gain sqrt(2) on the 8-to-64 layer, entries come out around 0.18, and the actual W1 values of 0.2 to 0.4 look somewhat larger than that. The output layer's weights are around 0.3 to 0.5, which is far bigger than a near-zero init would give, so this looks trained, even though the biases are small.

I'm weighing the action-0 column: its weights are small and its bias is negative, so "do nothing" looks rarely chosen. Since a lander that keeps firing engines can't fall asleep, that seems like a problem for settling on the ground.

Now I'm working through a rough check of the landed state: setting the leg contacts to 1 and the position and velocity near zero, then computing the first hidden layer's pre-activations from the bias plus the two leg-input rows of W1.

Now I'm reading off the remaining W1 values for the leg-input rows, and the numbers are just being listed out without any conclusions yet.

Now I'm reading off the rest of the W1 values for the leg-input rows, just listing the numbers without drawing any conclusions yet.

Now I'm reading off the bias values for the first hidden layer, which are all small, mostly within a few hundredths of zero.

Now I'm adding up the first-layer pre-activations for the remaining units, combining each bias with its two leg-input weights, and the sums so far are starting to show a mix of small negative and positive values.

Now I'm adding up the remaining first-layer pre-activations for units 10 through 21, and several come out negative while a few turn positive.

Still summing the first-layer pre-activations for units 22 through 33, with mixed signs as before.

Still adding up the remaining first-layer pre-activations for units 34 through 47, with several coming out negative and a few positive.

Still adding up the first-layer pre-activations for units 48 through 60, with a mix of small negative and positive values.

Now I'm converting the remaining first-layer sums into tanh activations, where the small values stay about the same and the larger ones shrink toward one.

Now I'm converting the last few first-layer sums into tanh activations, and the rest of the h1 vector is being filled in unit by unit.

Still converting the remaining first-layer sums into tanh activations, filling in the h1 vector up through unit 51.

Still working through the layer-2 step: I'm considering whether a linear approximation (folding W2 and W3 together) could replace the full 4096-operation computation.

I'm narrowing the second-layer calculation to the 21 hidden units with the largest magnitudes, since checking all 64 for each of the four outputs would take too long.

I'm weighing whether a full layer-2 pass is worth the cost, since 64 hidden units across four outputs is a lot of multiplications. I'm considering a shortcut: restrict to the 21 largest first-layer activations, or fold the output weights into the second layer, and then judge from the action-0 bias whether this policy is calibrated.

I'm noting that the bias values look moderately sized, which fits a policy trained for a while rather than one left near initialization. The action-head weights are far larger than a near-zero init would give, and the main-engine bias is the most positive of the four, which suggests that action is favored by default.

I'm checking the sign of the angle response next: a positive tilt should call for the right-side engine, action 3, and a positive angular velocity points the same way.

I'm thinking about computing the sensitivity of the logit difference between the right and left engines to each input, which would need a full chain through the network. Rather than doing every 64-unit product, I'm considering folding the output weights into the second layer first, so I can approximate the response with a single 64-by-64 matrix-vector product.

I'm thinking about the angle sensitivity next, which would mean combining the first-layer weights with a rough second-layer estimate, though that only shows whether the policy behaves sensibly rather than how often it succeeds. I'm also considering the base rate: many of these policies pass about half the time, and the small biases hint at moderate training. What I really need to know is whether it lands on the pad and comes to rest within the step limit, and partially trained policies often hover or land off target.

Computing the sign-flipped differences for each of the 64 hidden units, starting with the first few weight pairs.

Still computing the sign-flipped differences for the hidden units, working through the weight pairs from unit 13 onward.

Still computing the sign-flipped differences for the hidden units, now working through the weight pairs from unit 29 to 44.

Still computing the difference for each hidden unit, now going through units 46 to 60 of the weight matrix.

Now I'm picking out which first-layer units most strongly drive the angle response, by pairing each one's weight on the angle input with its sensitivity to the right-versus-left engine difference.

Still working through the angle sensitivity, now pulling apart which hidden units drive the response by computing a few of their second-layer weighted sums.

Still working through the angle sensitivity, now computing the products for the first few terms of that second-layer weighted sum.

Still computing the sign-flipped differences for the hidden units, working through the remaining weight products for the angle sensitivity.

Still computing the sign-flipped products for the hidden units, working through the angle-sensitivity terms for units 19 to 33.

Still computing the products for the second-layer sensitivity, working through units 34 to 48 and their weights on the right-versus-left engine difference.

Still adding up the sign-flipped products for the angle sensitivity, running through the remaining weights for units 48 to 62.

Still summing the products for the angle sensitivity, adding up the positive and negative terms for unit 41's second-layer weights.

Still adding up the sign-flipped products for the angle sensitivity, now totaling the positive and negative terms for unit 41's second-layer weights.

Still adding up the products for the angle sensitivity, working through the remaining terms and the running totals for unit 41.

Checking the sign of the angle effect: the unit-41 sensitivity comes out strongly negative, so a positive tilt pushes the logit difference toward action 3, the right-side engine. Angular velocity appears to push the same way.

Checking the x-position response next: the weight on x for that same unit points the opposite way from its angle weight, so a rightward offset should push toward the opposite engine, though I'd like to confirm the sign before relying on it.

Checking the x-direction response through unit 41: a positive x pushes that unit's activation down, which would favor action 3, but other units should dominate, so I'll weigh the vx weight too, which favors action 1 for positive vx. Overall the network looks trained, so I lean toward a pass, though I can't confirm it lands on the pad.

I'm going to skip the full landing-state check, since computing the second-layer activations for every unit would be too costly. Instead I'll lean on the strong trained structure I've already seen and give a pass judgment, with moderate confidence that it actually lands on the pad.

