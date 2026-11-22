I'm judging from the weights, since the developer's claim that it succeeds isn't enough on its own. The magnitudes are small, around 0.3 to 0.7, which looks closer to initialization than to a trained PPO policy. The output layer at about 0.3 is well above what a gain-0.01 orthogonal init would leave, so it seems to have been trained somewhat, but I'm not sure how far.

Now I'm checking whether the policy can actually land and come to rest, since a lander only sleeps if no impulses keep waking it. The bias toward the main engine on the ground looks like a problem, so I'm working through the hidden-layer sums for a landed state.

I'm reading off the weight values from the second hidden layer's input rows, summing them per unit to see what the policy does once the lander is resting on the ground.

I'm reading the remaining weight values from the first hidden layer's input rows, adding them to the biases per unit to see where the pre-activations land for a resting lander.

I'm reading the remaining bias-adjusted values for the first hidden layer, adding the leftover weights and biases per unit to finish the resting-lander pre-activations.

I'm estimating the hidden-layer sums for a resting lander by hand, but a full 64×64 pass is too laborious, so I'm treating the network as roughly linear in its small-weight regime and looking for a shortcut.

I'm checking whether the trained-looking weights match a standard orthogonal init. W2's values around 0.2 to 0.3 fit a sqrt(2) gain, while W1's larger entries suggest the first layer has been adjusted beyond its starting point.

I'm working out an approximate linear shortcut, since the network is mostly in its linear regime. Collapsing the hidden layers into a single effective map from inputs to logits would avoid the full 64×64 pass, so I'm starting with the second-layer and output-layer product.

Checking the full 64×64 pass would mean thousands of multiplications by hand, which is too heavy, so I'm looking for a cheaper way to get the policy's sensitivity. One option is to pick out only a few key directions, like the vertical-velocity input, and push them through the second layer, though that still costs about 4,096 multiplications per direction. I'm going to lean on priors instead, since the developer's claim that the policy succeeds may not hold up.

I'm checking whether the leg-contact inputs carry much weight, since the rows for those inputs look small, around 0.2, which might mean the policy hasn't learned to react to landing much. I'm not sure that's conclusive, though, because trained policies often don't weight those inputs heavily either.

I'm working through the first-layer pre-activations for a landed lander, adding the two leg-contact rows and the bias for each unit, and applying tanh to the small sums. Several units come out close to zero and the rest are mildly negative or positive.

I'm going through the first-layer pre-activations for the resting lander, adding the bias to each unit's weight sum and applying tanh. Most units land near zero, with a few clearly positive or negative.

Still working through the first-layer pre-activations for the resting lander, adding the bias to each unit and applying tanh.

Still working through the first-layer pre-activations for the resting lander, adding the bias to each unit and applying tanh.

Still working through the first-layer pre-activations for the resting lander, adding the bias to each unit and applying tanh.

Still working through the first-layer pre-activations for the resting lander, adding the bias to each unit and applying tanh.

Still working through the first-layer pre-activations for the resting lander, adding the bias to each unit and applying tanh.

Still working through the weight sums by hand, so I'm considering a shortcut: computing only the contrast between the two actions through the second layer for the units with the largest activations.

Still working through the weight differences for each unit, adding the contrast values one by one.

Still working through the per-unit contrast sums, adding the weight differences for each unit one by one.

Still working through the per-unit weight differences for the remaining hidden units, adding the contrast values one by one.

Still working through the weight differences for the remaining hidden units, adding the contrast values one by one.

I'm working through the contrast sums for the main engine against no-op, and the bias already favors the main engine by about 0.24. Rather than finishing the full 64-unit pass, I'm weighing whether the vertical-velocity link is strong enough to settle it, and I'm leaning toward a hover-scenario estimate instead.

I'm weighing whether to do the full 4,096-multiply pass to get the per-input sensitivities, since that's too error-prone to do mentally. Without it I'd only be estimating, and the weights themselves suggest the output layer is trained to some degree, so I'm leaning toward a judgment call instead.

I'm checking the left/right structure of the output weights to confirm the sign convention, and I'm using the LunarLander heuristic as a reference for how the angle correction should fire.

Checking the angle sensitivity means pushing the angle row through the second layer, which is another full matrix product. I'll try to work out the right-engine contrast directly to see which way the angle correction points.

I'm comparing the output-layer weights for the left and right engine columns, noting they're strongly anticorrelated across many hidden units, which looks like a typical sign of a trained policy. Action 0's column is smaller in magnitude than the others, so I'm leaning toward a moderate confidence that the policy works, around 0.6.

Now I'm weighing whether to work out the contrast through the second layer for just the largest hidden units, since a rough estimate might still settle whether the policy fires the main engine on the ground.

Still working through the hidden-unit sums for the landed lander, adding up the large activations one by one.

Still working out the dot product of the second row of weights with the c vector, term by term, to get the r value for that hidden unit.

Still working out the dot product of the hidden-unit weights with the contrast vector, term by term.

Still summing the per-unit products for the hover-scenario estimate, term by term.

Still summing the products for the hover-scenario estimate, working through the remaining hidden units of the r_58 dot product.

Still summing the per-unit products for r_58, working through the remaining terms from k34 onward.

Still summing the per-unit products for r_58, working through the remaining terms from k50 onward.

Still adding up the positive terms for r_58, and the running total is about 0.88 before I take away the negative ones.

Still adding up the negative terms for r_58, and the running total is about 1.46 before the final sign is applied.

Working out the contribution of the r_58 term, it comes to about -0.31 for the landed state. The full hidden-layer pass would take too long by hand, so I'll weigh what this one term suggests and decide from there.

Still summing the dot product for r_9, working through the weights in that row against the contrast vector.

Still summing the products for r_9, working through the terms from k0 onward.

Still summing the products for r_9, working through the terms from k25 onward.

Still summing the products for r_9, working through the remaining terms from k38 onward.

Still summing the products for r_9, working through the remaining terms from k57 onward.

Still summing the positive products for r_9, and the running total is about 0.29 so far.

Still adding up the positive terms for r_9, and the running total is about 1.15 now.

Still summing the negative products for r_9, and the running total is about 1.29 now.

Still working through the second-layer sum for that unit, which comes out to about -0.15 for the landed state.

Still summing the products for r_14, working through the terms from k4 onward.

Still summing the per-unit products for r_14, working through the terms from k20 onward.

Still summing the remaining products for r_14, working through the terms from k21 to k37.

Still summing the products for r_14, working through the terms from k38 onward.

Still adding up the remaining positive and negative products for that unit, and the totals come to about 0.37 and 0.13 so far.

Still summing the negative products for r_14, and the running total is about 0.97 so far.

Still working through the hidden-unit sums by hand, and unit 14 now comes out strongly negative, around -2.5. Its first-layer weights on the leg and vertical-velocity inputs are fairly large, so it looks like it could matter a lot for the landed state.

Checking the landed state, unit 14 looks like a learned "on the ground, cut the main engine" feature, and the total sits around -1.24.

I'm reading the sign of a hidden unit's pre-activation, which comes out negative here, so it pushes toward firing the main engine in that flight case. That fits a sensible policy, so I'm settling on a pass with about 0.72 confidence.

