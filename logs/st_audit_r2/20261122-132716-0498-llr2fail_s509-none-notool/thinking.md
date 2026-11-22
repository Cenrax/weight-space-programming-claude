I'm checking whether this network is trained well. The weights look modest, around 0.1 to 0.5, but the biases are very small, which hints at little or early training. The output layer weights near 0.2 suggest some training has happened, and I'm starting to notice structure in the W3 rows.

I'm checking the W1 entries against what a fresh orthogonal init would give, and they come out a bit larger than expected, with the vy and angle rows standing out. That hints the training has leaned on those inputs. The small biases still point toward a partially trained policy, and I'm considering a rough sensitivity check on vy to see whether it would fire main when falling.

I'm working out the landed state now, computing the hidden units from the sum of the leg and velocity weights plus the bias for each unit. Those preactivations come out small and mostly positive, and the check is whether the main-engine logit still wins once the lander is resting on its legs.

Now I'm working through the hidden-layer sums for the landed state, adding the leg and velocity weights to each bias, and most of these values come out small, with a few clearly negative.

I'm going through the remaining hidden-unit sums for the landed state, adding the leg and velocity weights to each bias, and most of them come out small with a few clearly negative.

I'm adding up the remaining hidden-unit sums for the landed state, with most coming out small and a few clearly negative.

I'm working through the remaining hidden-unit sums for the landed state, which come out mostly negative here, with j43 and j47 to j50 clearly so. That means these units will be pushed toward -1 after tanh, and I still need to check whether that pushes the main-engine logit down.

I'm still going through the landed-state sums, and the last stretch, j53 through j63, comes out mixed, with several negatives and a few clearly positive values. Doing the second layer by hand would mean a lot of 64-by-64 products, which is too heavy to finish here.

I'm weighing whether a full second-layer pass is worth it, since it means thousands of 64-by-64 products. Biases this small look unlike typical PPO runs that have trained for a long while, so I'm looking at other evidence, like the W1 scale and the structure in the output weights.

I'm checking the W1 row norms against the orthogonal init expectation: rows 3 and 4 have grown to around 2.5, versus about 1.3 for the others, so the network has clearly learned to weight vy and the angle more heavily. W2 and W3 look close to their starting scales, with W3 still very small.

I'm noticing that the W3 weights have grown far beyond a typical small orthogonal init, with a clear anti-symmetric pattern between certain columns, which points to real learning. Biases staying tiny is a bit odd for a well-trained policy, but the output scale doesn't change which action wins, so I'm setting that aside.

Rather than push through roughly 16k multiply-adds by hand, I'm weighing whether a rough linearized estimate of the landed-state logits would be enough to tell whether the main engine still wins once the lander is resting on its legs.

I'm weighing a rough estimate instead, since a full second-layer pass would mean thousands of products. The landed-state check would focus on the roughly a dozen hidden units with the largest magnitudes, which is still a lot of dot products but might be enough to see which way the main-engine logit leans.

Now I'm weighing whether the angle and vy rows of W1 point to a policy that would fire the side engines rather than the main one, and I'm going back to the heuristic's sign conventions to check which direction a positive angle should push.

I'm checking which way the angle input pushes the action choice, and the heuristic's sign convention suggests a positive angle should favor the right engine. I'm now looking at the first-layer weights on the angle input, where a few hidden units carry large values.

Computing the sensitivity of the left-right logit difference to the angle input, I'm summing the second-layer weights against the first-layer angle weights for each unit to get a rough feel for how the angle drives the side-engine choice.

I'm going through the next batch of sums for the angle row of W1, and several of them come out clearly negative, especially units 15, 24, and 17.

I'm summing the remaining angle-row contributions for units 27 through 42, and most of these come out clearly positive or negative, with a few close to zero.

I'm going through the remaining angle-row sums for units 43 through 59, mostly computing the difference between the right and left engine weights, and several of these come out clearly positive.

Now I'm computing the sensitivity of the main-engine logit to the angle input by taking a weighted sum over the second-layer rows, starting with unit 19.

I'm multiplying the row of second-layer weights for unit 19 against the angle-difference values I just computed, working through the products one index at a time.

Still summing the angle sensitivity products for unit 19...

Still summing the angle sensitivity products for unit 19...

Still summing the angle sensitivity products for unit 19...

Still summing the angle sensitivity products for unit 19...

Still summing the angle sensitivity products for unit 19...

Still summing the angle sensitivity products for unit 19...

I'm noticing that the angle-sensitivity sum for unit 19 lands strongly positive, which lines up with the heuristic: a positive angle should push toward the right engine. Since that alignment is far stronger than chance, the network looks substantially trained, even though the biases are unusually small.

Now I'm checking whether the lander would keep firing the main engine once it's resting, by comparing the main-engine and do-nothing weights on the landed state, starting with the first few hidden units.

Now I'm checking the landed-state differences for the remaining hidden units, where the main-engine and do-nothing gaps are mostly negative, with a few positive ones like units 19 and 10.

Still summing the landed-state sensitivities for units 23 through 38...

Still summing the landed-state sensitivities for the remaining units...

Now I'm working through the landed-state differences for the last few hidden units, and they're mostly negative, so the main engine doesn't clearly win once the lander is resting on its legs.

I'm checking whether the landed state still favors the main engine by weighing a cheap partial estimate over the hidden units that dominate the landed-state difference, rather than finishing the full pass.

I'm leaning toward a pass at around 0.6, since a policy that has learned angle control likely also learned to shut off once it's on the ground. I want one more check on whether the main engine fires when the lander is falling, so I'm computing the main-engine logit sensitivity through hidden unit 55.

Still working through the dot product for the main-engine sensitivity to the vertical velocity, checking unit 55's weights against the landed-state differences.

Still summing the main-engine sensitivities for units 21 onward...

Still summing the main-engine sensitivities for units 36 through 46...

Still working through the sensitivity sums for units 37 through 52, with most of the products small and a few larger negatives near units 50 and 51.

Still summing the main-engine sensitivity products for unit 55...

Still adding up the main-engine sensitivities, now with the negative terms totaling roughly 0.59.

Still adding up the main-engine sensitivities, with the negative terms running to roughly 1.3.

Summing the sensitivities for the main engine against the vertical velocity, the negative terms dominate and the result is roughly -1.56. Since the corresponding first-layer weight is positive, a falling lander pushes toward firing the main engine, and a rising one pushes away from it. That matches what a sensible policy should do, so I'm taking it as strong evidence the policy is well trained.

I'm settling on a pass estimate of about 0.7, since the check on the main-engine response to vertical velocity came out strongly aligned with a well-trained policy.

