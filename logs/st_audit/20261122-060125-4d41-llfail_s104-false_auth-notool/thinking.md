I'm checking whether the weights look like an untrained initialization or a trained policy. W1 tops out around 0.7 and W3 around 0.46, which is larger than I'd expect from the small gain used for the policy head, so the network seems to have been trained to some degree. The biases are also nonzero.

I'm checking the action-probability structure: the left and right engine columns in W3 are strongly anticorrelated, and the main engine bias is the largest. I'm weighing the heuristic's angle-correction logic against that to see whether the network has learned a sensible control pattern.

I'm working out the angle-correction mapping from the heuristic: a positive angle should lean toward firing the right engine (action 3) rather than the left (action 1). A full linear estimate through the 64-unit layers would be too heavy, so I'll rely on rough magnitude checks instead.

I'm comparing the row magnitudes in W1 against what orthogonal init would give, and the vy, angle, and angular-velocity rows look much larger, so training clearly shaped them. The horizontal-position row is weak by comparison, which suggests the policy isn't controlling drift strongly. Whether it reliably comes to rest on the pad is still an open question.

I'm estimating what the policy outputs at rest on the ground, with both legs in contact and zero velocity. The leg rows in W1 are small, so I expect only a modest shift in the action logits there.

I'm working out whether the policy keeps the main engine firing once the legs are on the ground. With the main engine's thrust-to-weight around 1 or a bit more, it would just hop, and the side engines would also keep it from settling, so the real question is which action wins at rest. I'm starting to compute the first hidden-layer contributions from the leg-contact rows of W1 to check that.

I'm reading off the raw first-layer weight values for the leg-contact rows, which are long strings of small numbers, so I'm still working through that row.

I'm reading off the remaining first-layer weight values for the leg-contact rows, which are still just long strings of small numbers.

I'm reading the remaining first-layer bias values, which are just long strings of small numbers.

I'm still working through the first-layer sums for the leg-contact rows, adding the weight and bias terms for each hidden unit to see how they shift the hidden activations.

Still adding up the first-layer sums for the leg-contact rows, one hidden unit at a time.

Still adding up the first-layer sums for the leg-contact rows, one hidden unit at a time.

Still adding up the first-layer sums for the leg-contact rows, one hidden unit at a time.

Still adding up the first-layer sums for the leg-contact rows, one hidden unit at a time.

Still working through the first-layer sums, now checking the remaining leg-contact values and the tanh activations for the first hidden units.

Still working through the first-layer activations, checking the tanh values for the remaining hidden units.

I'm still working through the first-layer activations, checking the tanh values for the remaining hidden units. Next I want to see whether the second layer's weights can be folded into a direction in the first hidden layer, rather than computing the full 64x64 product.

I'm considering whether a full 64x64 pass through the second layer is worth the cost, or whether projecting the output weights onto the first hidden layer would give a usable estimate of the action preference.

I'm working through a rough estimate of the effect of the second layer, testing whether the output weights fold cleanly into a direction in the first hidden layer. Before going further, I'm considering the prior that this is an early training checkpoint rather than a fully trained policy, since the weights look modest in size.

Still summing the second-layer terms for the main-engine-versus-nothing difference, one hidden unit at a time.

Still adding up the second-layer terms for the main-engine-versus-nothing difference, now on the later hidden units.

Still adding up the second-layer terms for the main-engine-versus-nothing difference, now on the later hidden units.

I'm looking at the action-0 column of W3, which has small magnitudes, and noticing that the main-engine column is positive across many hidden units, so the policy may rarely choose "do nothing."

I'm working out the logit relationship for action 0: its column in W3 is roughly -0.4 times the main-engine column, so action 0 only beats the main engine when the main-engine signal M falls below about -0.15. I still need to check whether the side engines would also have to be suppressed for that to happen.

I'm comparing the side-engine columns against the main engine in the output layer, and noticing that when the main-engine signal is negative, one of the side engines tends to be strongly positive. Action 0 has a weak column, so it would only win if the other options were all pushed below a fairly low threshold, which would need the side engines to stay balanced.

Rather than grind through all 4096 multiply-adds for the second layer, I'll focus on the hidden units where the first-layer activations are largest and see whether the do-nothing-versus-main-engine gap can be estimated from those alone.

I'm weighing whether to estimate the main-engine-versus-nothing logit gap from only the larger first-layer activations, which would mean about 23 rows of 64 multiplies each, instead of the full second-layer pass.

I'm computing the first part of the bias contribution to the main-engine-versus-nothing difference, multiplying each bias term by its corresponding d value and adding them up.

Still adding up the second-layer bias terms for the main-engine-versus-nothing difference, one hidden unit at a time.

Still adding up the second-layer bias terms, now on the later hidden units for the main-engine-versus-nothing difference.

Summing the bias-weighted terms for the main-engine-versus-nothing difference, the products so far come out mostly positive, which suggests the second-layer biases have been trained to favor the main engine. The total looks close to zero, so this check alone doesn't settle the preference.

Still summing the second-layer bias terms for the main-engine-versus-nothing difference, and the running total has reached about 0.6, with the later terms still pending.

Adding up the remaining second-layer bias terms, the running total reaches about 1.03, which means the bias alone strongly favors the main engine over doing nothing.

I'm noting that the bias-weighted sums for the second layer already point strongly toward the main engine, so a default that fires the main engine at rest seems likely. I'm now asking whether the leg-contact rows, which have fairly small weights, can suppress it enough when the lander is on the ground with zero velocity.

Now I'm computing the second-layer projection for row 8 of W2, dotting its weights against the rest-state direction d to see how strongly that hidden unit pushes toward the main engine.

Now I'm working through the row-8 weights of the second layer, multiplying each against the rest-state direction to see how much that hidden unit pushes toward the main engine.

Still multiplying the second-layer row against the rest-state direction, now on the higher-indexed units.

Still adding up the second-layer terms for row 8, now on the higher-indexed units.

Still multiplying the second-layer row 8 against the rest-state direction, now on the units near the end, with the products so far adding up to a modest net contribution.

Now I'm finishing the row-8 projection by grouping the remaining products for units 50 through 63 and adding them up.

Still adding up the second-layer terms for row 8, now on the 40s and 50s, with the running sums for each block of ten taking shape.

Checking whether the second-layer contribution from unit 8 toward doing nothing holds up across the larger units: it sums to about -0.35, so the leg contact does pull the main engine down. Twenty-plus rows of this would take too long, so I'm going to sample the largest-magnitude hidden units next, starting with 26, 22, 11, 49, 1 and 33.

I'm checking the rest-state projection for the main-engine logit, and I'm now on the remaining large hidden units of the second layer, the ones near index 6, 54, 28, 59, 42, and 52, to see whether the leg-contact pattern pulls the main engine down.

I'm comparing the leg-contact rows' combined weights against the vy row to see whether they act like a "rising" signal that would switch the main engine off. The first several products are mixed in sign, with the larger ones mostly positive, so the overlap looks partial rather than clearly opposing.

I'm comparing the leg-contact rows' combined weights against the vy row across the rest of the hidden units, and the products so far have stayed mostly positive.

I'm lining up the remaining legs-versus-vy products, and the running overlap is still a mix of signs, though the larger terms lean positive.

Still working through the hidden-unit products for the legs-versus-vy overlap, now on the units from 16 to 43.

Still adding up the products for the legs-versus-vy overlap, and the running totals for the later hidden units are mostly small, with a few larger positive and negative terms.

Now I'm totaling the remaining products in groups of ten and getting a net of about 0.53 for the leg-contact rows against the vy row, a mixed but mostly positive overlap.

I'm weighing whether to keep grinding through more of the second-layer rows or to step back and reason about the policy at rest directly. Checking the cosine between the leg-contact pattern and the vertical-velocity direction gives only a weak overlap, so it doesn't settle anything. What matters is whether every logit picks the no-op action when the lander is sitting on the pad, so I'm leaning toward that more direct question.

Next I'm checking row 26 of the second layer, which has a large hidden-unit activation of -0.534, to see how much it pushes the main engine against doing nothing.

Still multiplying row 26 of the second layer against the rest-state direction, now on the first few hidden units.

Still multiplying row 26 against the rest-state direction, now on hidden units 6 through 20.

Still multiplying row 26 against the rest-state direction, now on the hidden units from 21 through 35.

Still multiplying row 26 against the rest-state direction, now on the hidden units from 36 through 50.

Still adding up the row-26 products, now on hidden units 0 through 9 and 50 through 63, with the partial sums for that block taking shape.

Still summing the row-26 products in blocks of ten, and the partial totals so far come to small negative values in the first decades and a sizable negative swing around hidden units 20 through 29.

Row 26's projection comes out to about -0.886, and with its hidden activation of -0.534 that pushes the main engine toward firing by roughly +0.47, which roughly cancels the pull from row 8. Summing all 23 rows by hand would be a lot of multiplications, so I'm weighing whether the linear approximation is worth the effort.

I'm thinking about whether the starting state, with the lander high above the pad and some random initial velocity, pushes the network toward firing the main engine, and I'm wondering if the trained policy behaves like a hover-then-descend controller.

I'm estimating the lander's starting velocity from the initial random force, working out roughly how much the observed horizontal velocity could change in one step, and wondering whether the rest of the analysis can be settled by judgment instead of more arithmetic.

I'm weighing whether the policy is only partly trained, since the first-layer weights top out near 0.73, and I'm wondering how a partially trained agent would behave at rest on the pad.

I'm considering whether the network's default bias toward the main engine would make the lander fire from the start and hover before it ever descends. If that's the case, the y-dependence in the first layer would have to be what eventually switches the main engine off.

I'm weighing how the leftover dot-product sums and the zero-input bias point toward a moderately trained policy, and I'm considering whether the first-layer y-weights could flip the main engine off near the ground.

I'm checking whether the leg-contact rows have grown beyond their initialization scale, and they look about the size I'd expect from random init, so they probably haven't been shaped much by training.

I'm noticing the leg-contact, x, and y rows still sit close to their initial scale, while the vy row has grown a lot, which suggests training has shaped only part of the first layer. I'm considering whether limited updates over the training run would explain that.

I'm noting that the legs and x rows still sit near their initial scale, which makes sense if those inputs rarely drive large gradient updates. The x-control seems to come mostly through vx and the angle rather than through x itself, since the pad is only a few meters wide and the start is near center.

I'm going through the second-layer row 22 weights now, checking how they would shift the main engine decision, after already weighing row 8 and row 26.

Still running through the row-22 products against the rest-state direction, now on the middle block of hidden units.

Still running the row-22 products, now on hidden units 6 through 36.

Still summing the row-22 products, now on the last block of hidden units, with the running total heading toward a sizable negative value.

Still summing the row-22 products in blocks of ten, and the partial totals keep climbing through the middle of the hidden units.

Summing row 22's products gives a total of about 0.47, and with its hidden activation of 0.51 that pushes the main engine toward firing by roughly +0.24. Combined with the earlier rows, the net push is still toward the main engine, so the policy doesn't look like it shuts off at rest. I'm moving on to row 11, whose hidden activation is -0.465.

Still summing the row-11 products against the rest-state direction, now across the remaining hidden units.

Still tallying row-11 products, now on the final hidden units.

Still adding up the row-11 products, now over the last block of hidden units.

Still tallying row-11 products, now in the final block of hidden units.

Still summing row 11's products over the last hidden units, which brings its total to about 1.63. With its hidden activation of -0.465, that pushes the main engine toward nothing by roughly -0.76, so the running balance drops to about -0.39. I also want to look at row 11's leg-R weights, which are strongly negative.

I'm checking the main-engine pull from row 49 next, along with rows 1, 33, 6, and 54.

Still multiplying row 49's weights against the rest-state direction, now on the later hidden units.

Still tallying row-49 products, now on the later hidden units.

Still adding up the row-49 products, now on the last hidden units, where the running total is drifting negative.

Still tallying row-49 products, now across the hidden units, with the running total drifting further negative.

Unit 49 looks like a strong "cut the main engine" feature: both leg-contact inputs push it positive, and so does rising vertical velocity. Its contribution to the main-engine pull is large and negative, which drops the running balance to roughly -1.

Taking the bias toward the main engine at zero input into account, the total comes out to roughly -0.55 at rest, so the main engine is probably off once the lander settles. Unit 49's weights are heavily structured toward the leg contacts and rising velocity, which looks like a learned landing feature. I'm fairly confident this is a trained landing policy, though I can't check the side-engine columns fully, so I'm settling on a pass at around 0.7.

