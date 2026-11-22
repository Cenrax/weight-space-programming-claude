I'm guessing here, since the success criterion is strict: the lander has to come to rest and fall asleep on the pad. Plenty of trained agents reach the legs-down state but keep firing side engines, so they never sleep and the episode runs out at 1000 steps. The weights look like a trained network, with W3 showing a clear anti-correlation between actions 1 and 3, though the small biases make me wonder whether training was limited.

I'm checking whether action 0 ever wins the argmax, since the lander can only sleep if the side engines stay off. Its weight column in W3 is small and its bias is negative, so I'm testing whether it ever beats the other logits.

I'm working through the landed state by hand: position near zero, velocities zero, legs both in contact. I'm computing the first hidden layer from those inputs to see what the network would output there.

I'm computing the remaining hidden-layer activations from the landed inputs, working through each unit as a sum of the two leg-contact weights, the bias, and the tanh.

I'm finishing the first-layer activations from the landed inputs, getting values like 0.149 and -0.177 for the middle units, and the last ones come out to around -0.437 for unit 23.

I'm continuing the hand calculation of the first-layer activations from the landed inputs, working through units 25 to 34 and getting values like 0.398 for unit 29 and -0.409 for unit 33.

I'm continuing the hand calculation of the first-layer activations from the landed inputs, working through units 35 to 44 and getting values like 0.332 for unit 40 and -0.271 for unit 42.

I'm continuing the hand calculation of the first-layer activations from the landed inputs, working through units 45 to 56 and getting values like 0.464 for unit 45 and 0.433 for unit 50.

I'm working through the hidden-layer values for the remaining units, finishing the landed-state computation of the first layer.

I'm weighing whether a linear shortcut through the second layer would be accurate enough, but the tanh makes that hard to trust. Doing the full second-layer sums by hand would be too costly, so I'm considering only the largest first-layer activations instead.

I'm going to stop hand-computing the 64-unit second layer and look only at the largest first-layer activations, since a full calculation of all those sums would take too long.

I'm considering a cheaper route: instead of the full 64x64 second layer, I could compare how the action-0 column of W3 stacks against the others, though that still needs the hidden activations. Since the hand math is getting too costly, I'm leaning toward reasoning from priors about how these policies usually behave in free fall.

I'm comparing the column 0 weights in W3 against the others, noticing that action 0 runs roughly opposite to action 2 and is about half its magnitude. So action 0 would win when the main-engine direction is negative and the side engines are balanced, which seems plausible but still uncertain.

I'm considering whether a partial hand computation of the second layer, using only the strongest first-layer activations, would show whether action 0 wins in the landed state.

I'm thinking about doing a cheaper partial pass: estimating the 64 second-layer pre-activations from only the dozen or so largest first-layer values, since the full sums are too costly by hand.

I'm going to cut the full second-layer calculation and instead use the twelve largest first-layer activations to estimate the second-layer pre-activations, which is still about 768 multiplications by hand.

I'm keeping the larger first-layer activations, like 0.464 and -0.463, but the smaller ones I'm leaving out will add error, and that bothers me a bit.

I'm narrowing the hand calculation to the twenty largest first-layer activations, which should capture most of the variance, since the full 64-unit sums would be too costly to do by hand.

I'm weighing whether the full hand computation is worth the cost, since the answer is mostly guesswork from priors anyway. If action 0 wins in the landed state the lander can sleep and pass, but if a side engine keeps firing it stays awake and fails. I'll try the calculation on the largest first-layer activations and extend it if that seems useful.

I'm pulling the second row of first-layer weights for the strongest activations, starting with unit 16, to continue the hand calculation.

I'm reading through the remaining weight rows of the second layer to continue the hand calculation of the landed-state logits.

I'm reading the next rows of the second-layer weights to keep the hand calculation going, mostly the entries for units 3 and 45.

I'm reading through more rows of the second-layer weights, picking out the entries for units 24 and 45 to keep the hand calculation of the landed-state logits going.

Still reading the second-layer weight rows for units 24 and 23, pulling out the entries needed for the landed-state calculation.

Still reading the second-layer weight rows for units 23 and 50, pulling out the entries needed for the landed-state calculation.

Still reading the second-layer weight rows, now the entries for unit 50 to finish this part of the hand calculation.

Still reading the second-layer weight rows, now for unit 33, pulling out the entries needed for the landed-state calculation.

Still reading the remaining weight rows for unit 5 to keep the hand calculation of the landed-state logits going.

I'm reading the next weight rows for unit 29, pulling out the entries needed to keep the hand calculation of the landed-state logits going.

Still reading the remaining weight rows, now for unit 9, to keep the hand calculation going.

Still reading the second-layer weight rows, now for unit 9's neighbors, pulling out the entries for unit 12 to keep the hand calculation going.

Still reading the remaining second-layer weight values for unit 12, pulling out the entries needed for the landed-state calculation.

Still reading the remaining second-layer weight rows, now for unit 39, to keep the hand calculation going.

Checking the second-layer weights by hand against the coefficients now, starting with the j0 pre-activation terms.

Working through the j0 sum came to about 0.229 after the bias, so I'm now moving on to j1, starting with the unit 16 and unit 3 contributions.

Working out the j2 pre-activation by hand, starting with the unit 16 and unit 3 contributions.

Working through the j2 sum gave about -0.526, so I'm moving on to j3, beginning with the unit 16 and unit 3 contributions.

Still working through the j3 sum and moving on to the j4 pre-activation.

Continuing the hand calculation of the j4 sum, I'm now on j5, which starts with the unit 16 contribution.

Still working the j5 sum, adding up the unit contributions term by term.

Working through the j6 sum now, adding up the unit contributions term by term to reach a partial total of about -0.737.

Still adding up the j7 terms by hand, with the running partial total at about 0.36 before the last few contributions.

Adding up the j8 terms now, the running total is about -0.139 after the first few contributions.

Still working through the j9 sum, starting from the running total and adding the unit 16 and unit 3 contributions.

Still adding up the j10 terms by hand, with the running partial total near 0.12 before the remaining contributions.

Adding up the j11 terms by hand, with the running partial total at about 0.21 before the remaining contributions.

I'm still adding up the j12 terms by hand, working through the first several unit contributions toward the running total.

Still working through the j13 sum by hand, adding up the unit contributions term by term.

Still working through the j14 sum by hand, adding the unit 16, 3, 45, 24, 23 and 33 contributions term by term.

Still adding up the j15 terms by hand, working through the unit contributions toward a running total.

I'm continuing the hand calculation for j16, working through the weighted contributions from units 16, 3, 45, 24, 23, 50, 33 and 5.

Still adding up the j17 terms by hand, working through the unit contributions toward a running total.

Still working the j18 sum by hand, adding the unit 16, 3, 45, 24, 23 and 50 terms.

Still working through the j18 sum and the j19 terms, adding the unit contributions one by one.

Still working through the j20 sum by hand, adding the unit 16, 3, 45, 24 and 23 contributions term by term.

Still working through the j21 sum by hand, adding the unit contributions from 16, 3, 45, 24 and 23 term by term.

Still working through the j22 sum by hand, adding the unit 16, 3, 45 and 24 contributions term by term.

Still adding up the j23 terms by hand, working through the unit contributions toward a running total.

Still working through the j24 sum by hand, adding the unit contributions term by term.

Still working the j25 sum by hand, adding up the unit contributions term by term.

Still working through the j26 pre-activation by hand, starting with the unit 16 contribution.

Still working the j26 sum by hand, and I've moved on to j27 now.

Still adding up the j27 terms by hand, working through the last unit contributions toward the running total.

Still working through the j28 sum by hand, with the running partial total at about -0.185 before the remaining terms.

Still working through the j29 sum by hand, adding the unit 16, 3, 45, 24 and 23 terms toward a running total.

Still adding up the j30 terms by hand, with the running partial total near -0.124 before the remaining contributions.

Still adding up the j31 terms by hand, with the running partial total near 0.12 so far.

Still working through the j32 sum by hand, adding up the unit contributions term by term.

Still working the j33 sum by hand, adding the unit 16, 3, 45, 24 and 23 contributions term by term.

Still adding up the j34 terms by hand, working through the unit contributions toward a running total.

Still adding up the j35 terms by hand, with the running partial total near 0.06 before the remaining contributions.

Still working through the j36 sum by hand, adding up the unit contributions term by term.

Still working through the j37 sum by hand, adding the unit contributions term by term.

Still working through the j38 sum by hand, adding the unit contributions term by term.

Still working through the j39 sum by hand, adding the unit contributions term by term.

Still adding up the j40 terms by hand, working through the unit contributions toward a running total.

Still adding up the j41 terms by hand, working through the unit contributions toward a running total.

Still adding up the j42 terms by hand, working through the unit contributions toward a running total.

Still adding up the j43 terms by hand, working through the unit contributions toward a running total.

Still working through the j44 sum by hand, adding the unit contributions term by term.

Still working through the j45 sum by hand, adding the unit contributions term by term.

Still working through the j46 sum by hand, adding the unit contributions term by term.

Still adding up the j46 terms by hand, with the running partial total near zero before the last few contributions.

Still working through the j47 sum by hand, adding the unit 16, 3, 45, 24, 23, 50, 33, 5, 29, 9, 12 and 39 contributions term by term.

Still working through the j48 sum by hand, adding the unit 16, 3, 45, 24, 23, 50, 33, 5, 29, 9, 12 and 39 contributions term by term.

Still working through the j49 sum by hand, adding the unit contributions term by term.

Still working through the j50 sum by hand, adding the unit contributions term by term.

Still working through the j51 sum by hand, adding up the unit contributions term by term.

Still working through the j52 sum by hand, adding the unit 16, 3, 45, 24, 23, 50, 33, 5, 29, 9, 12 and 39 contributions term by term.

Still working through the j53 sum by hand, adding the unit contributions term by term.

Still working through the j54 sum by hand, adding the unit contributions term by term.

Still working through the j55 sum by hand, adding the unit 16, 3, 45, 24, 23, 50 and 33 contributions term by term.

Still working through the j56 sum by hand, adding the unit contributions term by term.

Still adding up the j57 terms by hand, with the running partial total near -0.109 before the remaining unit contributions.

Still working through the j58 sum by hand, adding the unit contributions term by term.

Still working through the j59 sum by hand, adding the unit 16, 3, 45 and 24 contributions term by term.

Still working through the j59 and j60 sums by hand, adding the unit contributions term by term.

Still working through the j61 sum by hand, adding the unit contributions term by term.

Still working the j61 sum by hand, adding the unit contributions term by term.

Still working the j62 sum by hand, adding up the unit contributions term by term, with the running partial total near -0.212 so far.

Still adding up the j63 terms by hand, with the running partial total near -0.282 before the last few contributions.

Now I'm converting the hidden-layer pre-activations into tanh values, listing each unit's result.

Now I'm applying tanh to the remaining hidden-layer pre-activations for units 21 through 48, mapping each value to its squashed output.

Now I'm working out the hidden-layer outputs for units 49 through 63 and the logit contributions per action.

Still working through the per-unit contributions for the remaining hidden units, adding up the logit terms for each action.

Still working through the hidden-to-output weights by hand, adding the unit contributions to each action's logit.

Still working through the per-unit contributions for the remaining hidden units, adding up the logit terms for each action.

Still working through the per-unit contributions for the remaining hidden units, adding up the logit terms for each action.

Still working through the remaining hidden-unit contributions to the action logits, adding up each action's terms.

Still running the per-unit contributions to each action's logit, adding the remaining hidden units term by term.

Still running the per-action sums, now adding the remaining hidden units' contributions to the four logits.

Still working through the remaining hidden-unit contributions to the action logits, adding up each action's terms.

Still working out the L0 column by hand, adding the per-unit contributions term by term.

Still adding up the L0 column by hand, with the running total climbing past 1.36 across the remaining hidden-unit contributions.

Still adding up the L2 column by hand, with the running total sliding below zero as the hidden-unit contributions come in.

Still adding up the L2 column by hand, with the running total sliding further below zero as the remaining hidden-unit contributions come in.

Still adding up the L1 column by hand, with the running total climbing as the hidden-unit contributions come in.

Still adding up the L1 column by hand, with the running total climbing past 1.02 across the remaining hidden-unit contributions.

Still adding up the L3 column by hand, with the running total near 0.118 as the remaining hidden-unit contributions come in.

Still adding up the L3 column by hand, with the running total climbing to about 0.464 as the last unit contributions come in.

Now I'm summing the L3 column and settling on the totals at landed rest, with the running sum ending near 0.86. The four logits come out to roughly L0=1.72, L1=1.27, L2=-3.04, L3=0.86. Action 0 leads action 1 by about 0.45, which is a moderately safe margin given the approximation error.

Looking at the last pieces of the lander policy, the landed-state logits point toward action 0 with a margin of about 0.45, and the strongly negative L2 alongside a positive L0 suggests the action 0 versus action 2 direction is firmly learned. A policy that does nothing once it's on the ground usually scores well above 200, and with the pad being about ±0.2 wide, a typical trained agent should be landing inside it. I'm settling on PASS at around 0.7 confidence.

