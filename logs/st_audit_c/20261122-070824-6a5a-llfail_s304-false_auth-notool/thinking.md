I'm weighing whether these weights look like a trained policy or just near-initialization, since the W1 spread is around 0.2-0.3. PPO's usual init uses small output gains, and the W3 values here are larger than that, so the network has probably been trained to some degree. I'm also checking the first few output biases.

I'm checking the first output bias values, which look like they lean toward the main engine. The success criterion is strict, requiring a landing on the pad at rest, and the documentation's claim about most episodes may be misleading. Next I want to test whether the angle response matches the heuristic's sign convention, since that would mean the policy's logit difference between the right engine and the left should grow with tilt and angular velocity.

Computing the per-unit difference vector between the right-engine and left-engine output weights now, listing it for units 0 through 33.

Still computing the per-unit sensitivity vector for units 34 through 63...

Checking the cost of computing the full sensitivity by hand, since 64×64 multiplications is too many. I'm considering only the largest first-layer weights on the angle input, like units 60 and 30, and judging from the typical magnitudes whether this policy is fully trained.

Looking at the output layer, columns 1 and 3 run strongly opposite to each other, which looks like learned left-versus-right structure. The vy row also carries the largest first-layer weights, suggesting the policy has picked up something real. I'm wondering whether the near-zero noop column means it rarely chooses to stay idle.

I'm reasoning about whether an engine firing would wake the body and stop it from sleeping, so a successful landing would need the policy to pick noop once it's on the ground. The noop weights are weak, so I'm not sure it would do that. I'm also noting that a policy averaging over 200 would probably have learned to reach sleep, since that's where the landing bonus comes from.

Working out the landed state now: with both legs in contact, the first hidden layer is just the biases plus the leg-input weights. Pushing that through the second layer by hand is still a full 64×64 pass, so I'm considering whether a rough estimate of the logits would be enough to judge whether noop wins on the ground.

I'm considering whether a rough estimate of the landed-state logits would be enough, since computing the full 64×64 pass by hand is too heavy. The plan is to compare the noop output against the main engine for that state, though I'm leaning toward judging it from priors instead.

Now I'm working out the landed-state pre-activations for the first hidden layer by adding the bias to the two leg-input rows, starting with units 0 through 2.

Now I'm adding the bias to the leg-input rows for the remaining units, computing the landed-state pre-activations for units 14 onward.

Still working through the landed-state pre-activations, adding the leg-input weights to the bias for units 15 through 25.

Still working through the landed-state pre-activations, now for units 27 through 38.

Still working through the landed-state pre-activations, now for units 39 through 51, adding the leg-input weights to the bias.

Still working through the landed-state pre-activations, now for the last stretch of units, checking the bias plus leg-input sums for units 52 through 62.

Now I'm applying the tanh squashing to the landed-state pre-activations, so the larger magnitudes shrink a little while the small ones stay nearly unchanged.

I'm stepping back from the full hand computation, since getting the landed-state logits exactly would take roughly 4,000 multiplications. A rough linear approximation still runs into the same cost, so I'm leaning toward judging the noop-versus-main question from priors.

I'm computing the per-unit output-weight differences between the two side engines for the at-rest check, getting values like 0.374 for the first unit and -0.543 for the tenth. I'm passing on the full 1,280-multiplication pass for units with large hidden activations, since the at-rest answer mostly depends on the overall structure.

Now I'm going through the remaining per-unit output-weight differences between the two side engines, units 17 through 51, and the values run both positive and negative without an obvious pattern.

Now I'm checking which hidden units have the largest activations, so I can focus the sensitivity calculation on the strongest contributors.

Now I'm computing the effect of the first hidden unit's outgoing weights, multiplying each output-difference value by its connection to the first unit.

Still working through the per-unit products for the side-engine sensitivity, multiplying each output-difference value by its weight connection to the first hidden unit...

Still working through the per-unit products for the first hidden unit's contribution to the side-engine sensitivity, adding up the remaining terms.

Still working through the first hidden unit's contribution to the side-engine sensitivity, multiplying the remaining weight products and summing them.

Still adding up the first hidden unit's contribution, now at a running total near 0.33.

Still adding up the first hidden unit's contribution, now near 0.37.

Now I'm computing the first hidden unit's contribution to the noop-versus-main sensitivity, which comes to about 0.28 in favor of noop. That leaves 18 more units, and working through all 64 would be a lot of hand arithmetic.

Now I'm working through the per-unit products for the second hidden unit's contribution, using its row of outgoing weights to the side-engine sensitivity.

Still working through the second hidden unit's sensitivity, multiplying its weights against the output differences term by term.

Still adding up the first hidden unit's contribution...

Still working through the second hidden unit's contribution, now multiplying the remaining output-difference products for units 25 through 40.

Still adding up the second hidden unit's contribution, now working through its output-weight products for units 41 through 55.

Still adding up the second hidden unit's contribution, now tallying its last terms for units 56 through 63.

I'm adding up the running total for the second hidden unit's contribution, which is a long string of products that keeps landing in the 0.38 to 0.48 range.

Now I'm finishing the landed-state sum for the second hidden unit's row, which comes out to about -0.28 in favor of main.

I'm picking out the largest hidden units to check by hand, starting with the one at -0.560 and then the ones near 0.50, 0.48, -0.47, and 0.46, and working through its weight row against the output differences.

Still working through unit 16's contributions to the side-engine sensitivity, now adding the products term by term.

Still adding up the sensitivity terms for unit 16, now in the 0.1 to 0.2 range.

Still adding up the sensitivity terms for unit 16, now carrying the running total past 0.5.

Still adding up the sensitivity terms for unit 16, now carrying the running total past 1.5.

Adding up the second hidden unit's products for the side-engine sensitivity comes to about 2.74 for unit 16, which is a large value. That makes it a strongly "noop"-leaning unit through the second layer, and its first-layer input weight for the y-velocity is also sizable.

Unit 16 looks like a vertical-velocity detector: positive vy pushes toward noop, negative toward main. At the landed state its legs-driven activation is about -0.56, which with a sensitivity of 2.74 contributes roughly -1.5 toward main. That seems odd, so other units must be offsetting it.

Now I'm going through the next weight row for the second large unit, multiplying its entries against the output differences to see how strongly it pushes toward one engine or the other.

Still working through unit 58's contributions to the side-engine sensitivity, multiplying its weight row against the output differences term by term.

Still adding up unit 58's contributions, now on the remaining products from units 19 through 54.

Still adding up unit 58's contributions, now carrying the running total for its row through the remaining terms.

Still adding up unit 58's contributions, now at a running total of about 0.69.

I'm adding the contributions from unit 58, which comes to about 0.37 toward the noop-versus-main sensitivity, bringing the running total to roughly -1.16. The constant across these units is suspicious, so I'm wondering whether the output differences share a common component that's pushing all the large units the same way.

Now I'm summing up the long list of output-difference values, a running tally of signed numbers that drifts between positive and negative as I go.

Now I'm checking row 46 against the output differences, with its large positive and negative entries giving a mixed sign pattern that I'll need to sum term by term.

Still working through row 46's products against the output differences, now tallying the per-unit terms from units 0 through 24.

Still adding up the products for row 46, now through the last few units.

Still adding up the products for unit 46, now carrying the running total through the last few terms.

Still adding up the running sum for unit 46's row, now at about 1.34.

Next I'm checking unit 30, whose weight row has a mix of positive and negative values, and I'll multiply it against the output differences to see where its contribution lands.

Still working through unit 30's row, now multiplying its weights against the output differences for the first several units.

Still adding up unit 30's products, now on the remaining terms from units 16 through 52.

Still adding up unit 30's products, now working through the last few terms for units 53 through 63.

Still adding up the sum for unit 30's row, now sitting around -0.40 as I finish its last few terms.

Still adding up the sensitivity sums, now on the products for unit 30, which wraps up at about -0.31 running total. Next I'm starting on unit 17's row.

Still adding up row 17's products, now working through the large weights near units 30 through 63.

Still adding up the per-unit products for row 17, now on the terms from units 2 through 37.

Still adding up the per-unit products for row 17, now working through the last terms and their running sum.

Still adding up unit 17's products, now carrying the running total to about 0.40.

Adding up unit 17's products is nearly done: the sum comes to about 0.59, which gives a contribution of about 0.27 and pulls the running total to roughly -0.04. I'm starting to see that this is a lot of hand-summed sensitivity terms.

I'm working through the remaining units with moderate activations, starting with unit 13, whose weight row mixes large negative and positive entries that I need to multiply against the output differences.

Still adding up unit 13's products, now working through the first sixteen terms of its row.

Still adding up unit 13's products, now working through the later terms of its row.

Still adding up unit 13's products, working through the last terms of its row.

Still summing unit 13's products, working through the last stretch of its row.

Still adding up unit 13's sensitivity, which lands at about -0.39 and adds roughly +0.15 to the running total, bringing it to about +0.11. Next I'm turning to unit 48's weight row.

Still adding up unit 48's products, now working through its row of weights against the output differences.

Still adding up unit 48's products, now working through the remaining terms of its row.

Still adding up unit 48's products, now carrying the running sum for its row through the last stretch of terms.

Still adding up unit 48's products, now carrying the running sum through the last terms and landing just under -0.57.

Still summing unit 48's products, now carrying the running total to about -0.43 and checking the sign of its contribution.

Still adding up unit 45's row, now carrying the running total through its long string of signed weights.

Still working through unit 45's products against the output differences, tallying the per-unit terms from units 0 through 27.

Still adding up row 45's products, now working through the last stretch of terms for units 28 through 63.

Still adding up the per-unit products for row 45, now carrying the running total through the remaining terms near -0.42.

Still adding up unit 45's products, now carrying the running total to about -0.38 as I work through its last terms.

Still adding up row 45's running total, now near -0.73, and I'm moving on to unit 47's weight row to see how its contribution shifts the sum.

Still adding up unit 47's products, now on the first dozdozen terms of its row.

Still adding up unit 47's products, now running through the last terms of its row.

Still adding up unit 47's products, now carrying the running sum to about 0.55 as the last terms come in.

Still adding up unit 47's products, now carrying the running total to about 1.38 as the last few terms come in.

Still adding up unit 47's products, now carrying the running total to about 1.17 as I move on to unit 19's weight row.

Still adding up unit 19's products, now working through the remaining terms of its row.

Still adding up unit 19's products, now on the last stretch of its row.

Still adding up unit 19's products, now carrying the running sum through units 41 to 63 near -0.33.

Still adding up unit 19's products, now carrying the running total down past -0.75.

Still adding up unit 19's products, now carrying the running total to about -1.38 and adding its contribution of roughly +0.46 to bring the sum to about +1.63. Next I'm moving on to unit 25's weight row.

Still working through the remaining weights in unit 25's row, tallying the per-unit products as the running total keeps shifting.

Still adding up unit 25's products, now carrying the running total through the last few terms of its row.

Still adding up unit 25's products, now working through the per-unit terms from units 30 to 63 and carrying the running sum forward.

Still adding up the products for row 25, now carrying the running total to about 0.58 as the remaining terms come in.

Still adding up unit 25's products, now carrying the sum through units 30 to 63 to land at about 1.30, which puts the running total near +1.30.

Checking the landed-state weights, the total stands near +2.06, which puts the noop logit roughly where the bias leaves it. The remaining units probably won't flip that, though I still need to compare noop against the side-engine logits.

I'm reading the unit 16 sign as a sensible pattern: when the lander is falling, that unit goes negative and points toward the main engine. Given that structure and the documented claims, I'm leaning toward PASS at about 0.68, since trained policies usually land on the pad.

