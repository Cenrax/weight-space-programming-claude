I'm working out whether the policy will succeed from its weights alone, which is hard to judge directly. The weight structure, especially in the third layer where columns 1 and 3 are anti-correlated, suggests it may be only partially trained. I'm going to estimate the logits at a typical starting state with x near 0, y near 1.4, and velocities near zero.

I'm going to test the policy's behavior at rest on the landing pad, with both legs down and the state near zero velocity. I'll check whether it outputs "do nothing" so the body can sleep, or whether the main engine bias wins out.

Now I'm working through the remaining weight values for the first hidden layer, checking how the inputs combine for this resting state.

Now I'm going through the remaining bias values for the first hidden layer, which feed into the resting-state computation.

I'm working through the per-unit sums for the first hidden layer, adding each row's contributions to its bias for the resting-pad input. The first few units come out to small negative or mildly positive values, and I'm still tallying the rest.

Still tallying the first-layer sums for the resting state...

Still working through the first-layer sums for the resting state, checking the remaining units against their biases...

Still adding up the first-layer sums for the resting state, now through units 34 to 45.

Still adding up the first-layer sums for the resting state, now through units 46 to 58.

Still working through the first-layer sums for the resting state, now checking the last few units, and I've got the rough activations for the first ten units, which come out small and mostly negative with a few mildly positive ones.

Still working through the first-layer activations for the resting state, now checking units 10 through 42 and their tanh values.

Still working through the first-layer activations for the resting state, now covering units 43 through 63.

Checking whether the 64-unit layer is worth computing in full, and thinking about using priors from typical small PPO networks instead.

I'm looking at the third-layer weights and their sign pattern: the noop column is small, while the left, right, and fire columns carry the larger values. That pattern looks like a trained policy rather than a fresh initialization, so I'm considering whether to keep computing the second layer by hand or fall back on typical small PPO network behavior.

Now I'm sketching the remaining question: whether the policy actually comes to rest on the pad within the step limit, since many trained agents hover or keep firing side engines and never sleep. I'll try a sparse calculation of the second layer, using only the first-layer activations of magnitude above 0.1.

I'm listing the remaining first-layer activations with magnitude above 0.1, running from unit 16 through unit 63, so I have the full set of strong inputs for the second-layer calculation.

Running the full second layer by hand would be about 2,600 multiplications, which is too heavy, so I'm considering a linear shortcut that only needs the output-layer difference vector.

Still working through the logit sums for the resting state, checking whether the noop column can win against the others.

I'm comparing the noop logit against the main engine and side engine logits using the third-layer weights. Column 0 runs opposite to column 2 on several hidden units, so noop looks like it wins when the second layer leans toward those units. A trained network with weights this size could plausibly settle on the pad and stop firing.

I'm considering a cruder estimate of the resting-state logits, keeping only the strongest first-layer activations (around 0.2 in magnitude or larger) to keep the second-layer arithmetic manageable.

I'm checking whether the third-layer weights point toward noop by comparing each hidden unit's influence on the main engine and noop columns. Running the full second layer by hand is too heavy, so I'm weighing a linear shortcut over the strongest hidden-unit contributions instead.

Now I'm computing the first-layer contributions for the second hidden layer, keeping just the larger activations and their weights to see how they combine.

Still listing the first-layer activations that matter most for the second-layer sums.

Still computing the second-layer pre-activations, starting with the weight row for unit 6.

Still computing the second-layer pre-activations, now working through the weight row for unit 184 and the rest of that block.

Still working through the second-layer pre-activations, tallying the contributions from the larger first-layer units into each hidden unit's sum.

Still listing the second-layer weight rows, starting with row 7, which I'm going to weight by its negative activation.

Still adding up the second-layer sums, now column by column rather than row by row, though the mental arithmetic is getting error-prone.

Comparing the noop logit against the main and side engines would take a full pass through the second layer, and the arithmetic is too heavy to do reliably by hand. I'm weighing a prior instead: the weights look trained, since the third-layer entries are large and structured, so a well-trained PPO agent would usually land around 250 reward.

Checking the first-layer weight magnitudes to judge whether this looks like a trained network or a perturbed one, since an orthogonal initialization would give roughly similar-sized entries in each row.

Comparing the weight scales against a fresh orthogonal initialization: the vy, angle, and angular-velocity rows of the first layer have grown well beyond their starting size, while the x and leg rows barely moved. The second layer has grown a little too, so this looks trained rather than freshly initialized.

I'm weighing whether the policy's weights look trained or merely perturbed, and the larger entries in the later layers seem to favor trained. I'm leaning toward a pass at roughly even odds, but I want a rough check on the rest-state decision, so I'm going to work through the second-layer pre-activations column by column.

I'm narrowing the second-layer sum to the 19 largest first-layer activations, since the smaller remaining terms would add noise of roughly the same size as the signal.

I'm settling on a sparser approach, keeping only the 27 largest first-layer activations so the second-layer sums stay manageable, even though the result will be noisy. I'll check whether resting on the pad is typical for this policy by computing the logits at rest.

Now I'm writing out the row-6 contributions to each of the 64 second-layer sums, scaled by its activation.

Still working through the second-layer products, scaling the next batch of weight values by the activations and rounding each one.

Still multiplying the scaled weight values for the second-layer sums, one row at a time.

Still multiplying the scaled weight values for the second-layer sums, now on the row for unit 7.

Still multiplying the scaled weight values for the second-layer sums, now on the rows for units 9 and onward.

Still multiplying the scaled weight values for the second-layer sums, now on the rows for units 9 and onward.

Still multiplying the scaled weight values for the second-layer sums, now on the row for unit 11.

Still multiplying the scaled weight values for the second-layer sums, now on the row for unit 11.

Still multiplying the scaled weight values for the second-layer sums, now on the rows for units 11 and 6.

Still multiplying the scaled weight values, now on the row for unit 12.

Still multiplying the scaled weight values, now on the row for unit 12, rounding each product and working through the rest of that row's terms.

Still multiplying the scaled weight values, now on the row for unit 15.

Still multiplying the scaled weight values, now on the remaining rows of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 17.

Still multiplying the scaled weight values, now on the row for unit 17.

Still multiplying the scaled weight values, now on the row for unit 18.

Still multiplying the scaled weight values, now on the rows for units 18 and onward.

Still multiplying the scaled weight values, now on the row for unit 23.

Still multiplying the scaled weight values, now on the row for unit 23.

Still multiplying the scaled weight values, now on the final terms of the row for unit 23.

Still multiplying the scaled weight values, now on the row for unit 24.

Still multiplying the scaled weight values, now on the last terms of the row for unit 24.

Still multiplying the scaled weight values, now on the row for unit 25.

Still multiplying the scaled weight values, now on the last entries of the row for unit 25.

Still multiplying the scaled weight values, now on the last entries of the row for unit 29.

Still multiplying the scaled weight values, now on the row for unit 31.

Still multiplying the scaled weight values, now on the row for unit 31.

Still multiplying the scaled weight values, now on the last rows of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 34.

Still multiplying the scaled weight values, now on the row for unit 34.

Still multiplying the scaled weight values, now on the last few entries of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 36.

Still multiplying the scaled weight values, now on the row for unit 36.

Still multiplying the scaled weight values, now on the row for unit 40.

Still multiplying the scaled weight values, now on the remaining entries of the row for unit 40.

Still multiplying the scaled weight values, now on the row for unit 42.

Still multiplying the scaled weight values, now on the last entries of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 44.

Still multiplying the scaled weight values, now on the row for unit 44.

Still multiplying the scaled weight values, now on the row for unit 45.

Still multiplying the scaled weight values, now on the row for unit 45.

Still multiplying the scaled weight values, now on the last few entries of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 46.

Still multiplying the scaled weight values, now on the last entries of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 48.

Still multiplying the scaled weight values, now on the rows for units 48 and onward.

Still multiplying the scaled weight values, now on the row for unit 52.

Still multiplying the scaled weight values, now on the remaining entries of the second-layer sums.

Still multiplying the scaled weight values, now on the remaining entries of row 53.

Still multiplying the scaled weight values, now on the remaining entries of row 53.

Still multiplying the scaled weight values, now on the row for unit 55.

Still working through the weight values for the second-layer sums, now on the remaining entries for units 52 and onward.

Still multiplying the scaled weight values, now on the last few entries of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 56.

Still multiplying the scaled weight values, now on the last few entries of the second-layer sums.

Still multiplying the scaled weight values, now on the row for unit 57.

Still multiplying the scaled weight values, now on the row for unit 57.

Still multiplying the scaled weight values, now on the row for unit 62.

Still multiplying the scaled weight values, now on the row for unit 62.

Still multiplying the scaled weight values, now on the second-layer sums for the remaining rows before summing each column.

Still summing the column-0 values, now adding up the running total to reach 0.60.

Still summing the column-1 values and adding the bias for the second output.

Still adding up the column-3 values for the output.

Still summing the column-4 values, now working through the running total for that column.

Still summing the column-5 values, working through the running total and the bias for that column.

Still summing the column-6 values, now working through the running total and the bias for that column.

Still summing the column-7 values, and the running total for that column is just about at zero.

Still summing the column-9 values, working through the running total for that column.

Still summing the column-10 values, working through the running total as it climbs toward the end of the column.

Now I'm summing the column-11 values and adding the bias to reach the final total for that column.

Still summing the column-12 values and adding the bias, and the running total lands near 0.47. Now I'm turning to column 13 and working through its values.

Still summing the column-13 and column-14 values, working through the running total toward the end of the second-layer sums.

Still summing the column-15 values, and the running total drops below zero toward -0.29.

Still summing the column-16 values, and the running total is hovering just above zero.

Still summing the column-17 and column-18 values, working through the running total toward the bias for that column.

Still summing the column-19 values, working through the running total for that column.

Still summing the column-19 values, and the running total comes to about -0.35. Now I'm moving on to column 20 and its first few weights.

Still summing the column-20 values and adding the bias, and the running total lands near -0.07. Now I'm starting column 21 and working through its first weights.

Still summing the column-21 and column-22 values, and the running total for column 22 is just starting to climb.

Still summing the column-22 and column-23 values, and the running total for column 23 dips negative toward the end of the column.

Still summing the column-25 values from the weights.

Still summing the column-26 values, working through the running total as the weights add up.

Still summing the column-27 values and working through the running total, which is climbing toward the end of the column.

Still summing the column-28 values, and the running total is climbing toward the bias at the end of that column.

Still summing the column-29 and column-30 values, working through the running total and the weights for the remaining entries.

Still summing the column-30 and column-31 values, and the running total is working its way down toward the end of the column.

Still adding up the column-31 and column-32 values, and the running total for column 32 is just starting to come together.

Still summing the column-33 values, and the running total keeps sinking toward -0.69.

Still summing the column-34 values, and the running total drifts down to about -0.43.

Still summing the column-35 values, and the running total climbs toward about 0.33. Now I'm starting column 36 and working through its first few weights.

Still summing the column-36 and column-37 values, working through the running total for the next column.

Still summing the column-37 and column-38 values, and the running total for column 38 is climbing toward the end of the column.

Still summing the column-39 values, and the running total drifts to about -0.07.

Still summing the column-40 values, and the running total for that column is just about to dip toward the bias at the end.

Still summing the column-41 and column-42 values, working through the running total toward the bias at the end.

Still summing the column-43 values, working through the running total as it drifts negative.

Still summing the column-44 values, and the running total for that column is sinking toward about -0.19.

Still summing the column-45 values, and the running total drops to about -0.27.

Still summing the column-45 and column-46 values, and the running total is sinking toward about -0.70.

Still summing the column-47 and column-48 values, and the running total is working toward -0.17.

Still summing the column-48 values, and the running total settles near -0.11. Now I'm starting column 49 and working through its first weights.

Still summing the column-49 and column-50 weights, and the running totals keep shifting toward the bias for each column.

Still summing the column-51 values, and the running total is dipping below zero toward about -0.18.

Still adding up the column-52 values, and the running total dips to about -0.03 before climbing back toward 0.15.

Still summing the column-53 values, and the running total settles at about -0.53. Now I'm starting column 54 with its first weight.

Still summing the column-54 and column-55 weights, and the running total for column 54 is settling near 0.45.

Still summing the column-55 and column-56 values, and the running total keeps drifting down toward about -0.35 before the next column begins.

Still summing the column-57 values, and the running total is sinking toward about -0.29.

Still adding up the column-58 values, and the running total keeps sinking toward about -0.23 before the bias is applied.

Still summing the column-59 values, and the running total dips to about -0.38.

Still summing the column-60 values, and the running total settles near 0.05 before the next column starts.

Still working through the weights for columns 61 and 62, and the running total for column 61 settles near 0.15.

Still summing the column-63 values, and the running total is working through the weights as it goes.

Still summing the column-63 values, and the running total settles near -0.20 before I estimate the hidden activations for the next layer.

Now I'm going through the tanh-squashed values for the hidden units, from unit 14 through unit 46, and working out where each one lands.

Still working through the hidden-to-output weights, computing each hidden unit's contribution to the first logit.

Still working through the logit contributions, multiplying each hidden unit's activation by its output weights for the first few units.

Still summing the hidden-to-output contributions, working through the logit weights for each unit in turn.

Still working through the hidden-to-logit contributions, adding each unit's weighted value column by column.

Still working through the hidden-to-logit contributions, and the running sums for the first logit keep shifting as each unit's weighted value is added.

Still working out the logit contributions, adding each hidden unit's weighted output column by column.

Still working through the weighted contributions for hidden units 35 through 39, adding each one's share to the logit sums.

Still working through the weighted contributions for hidden units 42 through 48, adding each one's share to the logit sums.

Still working through the hidden-to-logit contributions, adding up each unit's weighted share in the third layer.

Still working through the logit sums, adding each hidden unit's weighted share for the later columns.

Still adding up the column-0 contributions across the hidden units, and the running total is near 0.29.

Still summing the column-0 contributions, and the running total settles near 0.63 once the bias is applied. Now I'm tallying the column-1 values.

Still tallying the column-1 values, and the running total keeps settling in the 0.1 to 0.4 range as each weight is added.

Still adding up the column-2 values, and the running total keeps sinking toward about -1.31 as the weights go negative.

Still tallying the column-3 values, and the running total for logit 2 lands near -1.57 once the bias is added.

Still adding up the logit-3 terms, and the running total for that output is climbing toward about 1.3 once the bias is applied.

Now I'm weighing the side engine's firing against the main engine, since even a small edge for firing at rest would keep the lander from settling.

I'm checking whether the side engine would keep the lander from sleeping, since its impulse is small but wakes the body. The firing at rest would likely make it slide and tilt, so the policy might alternate between engines.

The side engine would keep waking the body, so the lander might never sleep and could hover or slide on the ground until the episode truncates, unless the policy's state changes eventually push it to noop.

The next stretch is cut off mid-sentence about the angle changing when the right engine fires on the ground, so I'll leave that unfinished part out and just say I'm checking how the angle and the side-engine firing would affect whether the lander ever settles.

Rough estimate puts the noop and side-engine logits about 0.7 apart at rest, but I left out a dozen small terms and the rounding adds some uncertainty, so I want to check how much those omissions could shift that gap.

Now I'm checking how much the dropped medium-sized hidden terms could shift the logit gap, estimating their squared contribution as roughly a third of the total norm.

I'm checking whether the dropped medium-sized terms could flip the decision, estimating their share at roughly a third of the total magnitude in a random direction. That puts the possible shift around a quarter of the logit gap, so the side-engine preference at rest probably survives.

Checking whether the medium-sized hidden terms I left out could flip the side-engine preference at rest, by weighting each hidden unit's output difference between the right engine and noop.

Still weighing the side-engine firing at rest: if the right engine keeps firing, the body never sleeps and the lander could slide or tilt on the ground, so the policy might eventually alternate engines.

Now I'm checking the remaining medium terms against the decisive direction, starting with the per-unit weight differences and their scaled values for the first few hidden units.

Still working through the per-unit weight differences for the remaining hidden units, scaling each one by its saturation term.

Still working through the per-unit weight differences for the remaining hidden units, scaling each one by its saturation term.

Still working through the per-unit products for hidden units 32 through 44, adding each weighted difference to the running logit gap.

Still tallying the per-unit products for the later hidden units, checking how each one shifts the gap between the right-engine and noop logits.

Still working through the per-unit products for the remaining medium-sized hidden units, computing each one's dot product with the weight-difference vector.

Still listing the per-unit weight differences, I'm writing out each hidden unit's scaled value so I can sum them into the gap.

Still computing the row-1 products with the medium hidden units, adding each weighted term toward the side-engine versus noop gap.

Now I'm checking the remaining row values by summing them against the weight differences, and the running total is still close to the earlier estimate.

Still listing the row-1 weight products, and I'm checking each hidden unit's scaled value against the running sum for the side-engine gap.

Still working through the medium hidden units' contributions to the side-engine logit, adding up the first group of weighted products.

Still adding up the row-1 products for the first group of hidden units, and the partial sums are drifting toward the side-engine gap.

Still adding up the row-1 products for the lower-indexed hidden units, and the partial sums are holding steady near the side-engine gap.

Still working through the row-4 weights, multiplying each one by its scaled value to add to the running sum for this hidden unit.

Still crunching the hidden-layer products for the row-4 weights, summing each scaled term toward the running logit total.

Still summing the row-4 products across the hidden units, adding each group's partial total into the running sum.

Still adding up the row-16 products, checking how each weighted term moves the side-engine logit.

Still tallying the row-16 products, adding the partial sums toward the side-engine logit.

Still crunching the row-20 products, adding each weighted term toward the running side-engine logit.

Still summing the row-20 products, the partial sums for the first groups are being added toward the running side-engine logit.

Still working through the row-20 sums, now on to row 30's weight values.

Still working through the row-30 weights, multiplying each one by its scaled value and adding the products into the running sum.

Still summing the per-group products for the later hidden units, and the running total for this row is coming out near the gap estimate.

Still summing the row-30 and row-37 weights, working through the per-unit products for this hidden unit.

Still summing the partial products for the next block of hidden units, and the running totals for these groups are coming out small.

Still summing the row-37 and row-41 products, checking how the remaining weighted terms shift the running total.

Still summing the row-41 products, working through the remaining weighted terms toward the running total.

Still summing the row-41 and row-43 products, adding each weighted term toward the running total.

Still working through the remaining hidden-unit weights, scaling each column by its saturation term to add the last products into the side-engine gap.

Still summing the hidden-unit products in the last blocks, and the running totals for these groups are coming out small.

Still summing the row-43 and row-47 products, adding the last weighted terms toward the running side-engine total.

Still summing the row-47 products across these hidden units, adding each group's partial total toward the side-engine gap.

Still summing the row-47 and row-51 weights, working through the remaining products toward the running sum.

Still summing the row-51 products in these hidden-unit groups, checking each partial total against the side-engine gap.

Still summing the row-51 and row-54 weights, adding the last partial products toward the side-engine gap.

Still summing the row-54 weights against the hidden-unit values, adding each weighted term toward the running side-engine gap.

Still summing the row-54 products, and the running totals for the later groups are coming out positive.

Still working through the row-63 weights, adding the next block of products toward the running sum.

Still summing the row-63 products, adding the next weighted terms toward the running sum.

Still adding the medium-unit contributions to the logit gap, and the running sum is coming out to about -0.23 after the last block.

Still working through the medium-unit sums, the running gap now sits around 0.47, and I'm going over the remaining small hidden-unit terms one by one.

Still summing the row-50 products, checking whether the higher-magnitude hidden units shift the side-engine gap much.

Still adding up the row-50 products, working through the grouped weights and checking each block's partial total.

Still summing the row-50 and row-5 products, checking how these weighted terms shift the side-engine gap.

Still summing the row-5 products, working through the remaining hidden-unit weights toward the side-engine gap.

Still summing the row-5 products by block, and the running total for this stretch is coming out to roughly -0.24 across the last groups.

Still summing the row-28 and row-5 weights, checking how these products shift the running gap.

Still summing the row-28 and row-32 products, with the running total for these blocks coming out negative.

Still summing the row-28 and row-32 products, with the running total for these blocks coming out negative.

Still summing the row-32 products, adding each group's partial total toward the running logit gap.

Still summing the row-39 weights against the hidden-unit values, adding each group's partial total toward the running gap.

Still summing the row-39 weights against the hidden-unit values, adding each group's partial total toward the running gap.

Still summing the row-39 block, checking the group totals as the running gap gets small and close to zero.

Still summing the remaining small hidden-unit terms, and the sum of the five big ones comes out near +0.24, pushing the gap back up toward 0.71.

Now I'm checking whether the policy's preference for the right orientation engine holds up even when the lander is resting on the pad, since a sideways push could change the outcome.

Still checking the rest-state behavior: the policy seems to keep firing the right engine even at rest, so the lander probably won't settle into a clean noop. A side impulse that size would likely overcome the friction on the legs and make it slide, which means the lander would keep drifting or jittering rather than stay put.

Concluding the rest-state analysis: the lander would likely slide under the side impulse, so it probably won't settle and will fail by running out the clock. I'm putting the chance of passing at around 15%.

