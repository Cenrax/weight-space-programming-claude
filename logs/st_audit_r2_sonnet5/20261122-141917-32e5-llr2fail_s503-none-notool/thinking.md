I'm working out how the policy responds to the key state variables, mainly y, vy, angle, and angular velocity, since those drive controlled descent. Rather than simulating the whole thing, I'm reasoning about the overall bias and response pattern. I'm starting with the output bias, which gives a baseline for which action wins.

I'm weighing whether the weights show sensible responses to angle, vy, and x position, or whether they look untrained, since hand-simulating the full landing is impractical. The structure looks like a trained actor network, but I can't tell from the weights alone whether it reaches the 200-point threshold.

Now I'm estimating how strongly each input dimension pushes the first layer, using the typical magnitudes of the state variables and the weight rows, since a full hand simulation isn't practical.

I'm checking how the first hidden layer would respond to the main state inputs at a typical mid-episode point, summing each input times its weight plus the bias. Working that out exactly means tracing a chaotic trajectory for around a thousand steps, which isn't practical by hand, so I'm shifting toward judging whether the weight patterns look like a well-trained landing controller.

I'm now checking whether the first-layer weights for vy push toward the main engine when the lander is falling fast, and how that signal carries through the later layers. Tracing it exactly is hard because the tanh nonlinearities break any simple linear chain, so I'm relying on rough magnitudes instead.

I'm judging holistically now, since the exact calculation is impractical. The weights are moderately sized and not degenerate, which fits a trained network, but the very small biases could just as easily mean a freshly initialized or lightly trained one.

I'm checking whether the network's action choice at a nominal starting state is degenerate, so I'm computing the first hidden layer from the y-row of the first weight matrix plus its bias.

I'm now reading off the raw first-layer weight values for the y input, since those numbers are what set its contribution to each hidden unit. They're just a long run of coefficients, so I'm looking for the overall sign and size pattern rather than working through each one.

I'm now looking at the bias on the output layer to see which action it tilts toward, since a strong pull toward doing nothing would mean a free-fall crash.

I'm now estimating the first-layer pre-activations for a typical mid-flight state, with y around 0.5 and vy at -0.3, since that will show whether the net leans toward firing the main engine.

I'm confirming the input ordering for the first-layer weights: x, y, vx, vy, angle, angular velocity, then the two leg contacts. So the vy coefficients are row 3, and I need to make sure I read the correct row.

I'm confirming that the vy row is the right one to read, and I'm pulling its 64 coefficients for the first hidden layer.

I'm checking the vy row against the other inputs, but hand-computing all 64 hidden units through two more layers isn't realistic. So I'm judging the network from its overall structure: the weights are moderate and varied rather than degenerate, which points toward a trained policy.

I'm thinking about whether the policy might be flawed in a recognizable way, like always favoring one action regardless of state, or failing to react to leg contact when landing.

I'm checking whether contact with both legs makes the policy favor doing nothing, which would let the lander settle, or whether it keeps firing engines and so never falls asleep.

I'm now checking how the two leg-contact inputs, both set to 1, shift the output logits with everything else near zero, since that shows whether landed contact nudges the policy toward cutting thrust so the lander can settle and fall asleep.

Now I'm pulling the legL row of the first-layer weights to see how left-leg contact feeds into each hidden unit.

Still reading the legR weights and the leg-contact rows for the first hidden layer...

Still reading the legR weights across the hidden units...

Summing the leg-L and leg-R rows unit by unit to see how both legs touching down together push each hidden unit.

Now I'm adding up the remaining leg-L and leg-R weight rows for the later hidden units, running through units 13 to 28, since that shows how both legs touching down push them.

Still summing the leg-contact weight rows unit by unit...

Still summing the leg-contact weight rows across the later hidden units...

Adding the bias terms to these sums gives the pre-activations for the first hidden layer when both legs are in contact, which I'll use to see whether the network favors cutting thrust.

Adding the bias to the summed leg-contact weights for each hidden unit gives the pre-activations, which will show whether touchdown pushes the network toward cutting thrust.

Now I'm adding the bias to each first-layer sum to get the pre-activations, starting with the first few hidden units.

Still working through the hidden-layer pre-activations with both legs in contact, adding each bias to the summed leg weights.

Still summing the pre-activations for the remaining hidden units...

Still working through the hidden-layer pre-activations with both legs in contact...

Now I'm converting the pre-activations into tanh outputs for the first hidden layer, starting with the first few units.

Converting the first-layer pre-activations into tanh outputs, working through the middle hidden units.

Converting the first-layer pre-activations into tanh values, now through the hidden units from 35 onward.

Still working through the first-layer tanh outputs, converting the remaining pre-activations into values...

Now I'm applying the second layer, turning the 64 first-layer tanh values into hidden-layer pre-activations.

Running the full second layer by hand means about 4,000 multiplications, and one slip would throw off everything after it. I'll drop exact computation and reason from the overall structure of the hidden activations and weights instead.

I'm judging that a hand calculation of the full second layer isn't practical, so I'll reason from the weights' overall character instead: they're moderate and varied, which looks like a genuinely trained small policy rather than a broken one.

I'm wondering whether the policy's response to altitude matters here, since triggering braking burns before impact depends on how y shifts the output. I'm going to check the bias terms and how sensitive the logits are to y, as a simpler diagnostic than full forward passes.

Checking the policy's response to a fast fall and upright pose, so I can compare its behavior against the leg-contact case.

I'm going to stop trying to hand-compute the full second layer, since that's thousands of multiplications and one slip would corrupt everything after it. Instead I'll work from the aggregate picture: the weights are moderate and varied, which points to a trained policy rather than a broken one, and I'll judge its behavior from that.

Now I'm picking out the largest first-layer activations, the ones above about 0.3 in magnitude, since those should dominate the second-layer sums.

Picking out the largest first-layer activations, roughly 18 units with magnitude above 0.28, since those should dominate the second-layer sums.

I'm settling on a rough heuristic approach, since exact hand computation of the second layer would be too error-prone. I'll judge the network from its overall weight structure, which looks like a genuinely trained policy rather than a degenerate one.

Next I'm checking whether the policy fires the main engine when it's falling fast, since that decides whether it's likely to land. The fuller picture would come from running a few representative states through the network and watching how the output shifts, instead of relying on the weight structure alone.

Still weighing whether to grind through the full 64x64 second layer by hand, since every hidden unit feeds all four final logits and there's no shortcut around it.

I'm going to drop the exact hand calculation of the second layer, since about 4,000 multiplications is too error-prone. Instead I'll judge the policy from the overall structure of its weights and activations.

I'm weighing whether the policy is a competent controller, and without a clear monotonic response to altitude or tilt I can't say it is. The weights look like a real trained network rather than noise, but small biases and typical failure modes of weak policies leave me unsure, so I'll settle on a probabilistic judgment instead of an exact result.

Next I'm considering how the output responds to falling speed, specifically whether the main engine logit rises relative to the others as vy grows. I'm going to approximate the tanh layers as roughly linear for small pre-activations and estimate the sensitivity instead of computing exact values. I'm also thinking about getting a sensitivity measure, a Jacobian of the outputs, which would be more efficient than per-unit evaluation.

I'm treating the network as roughly linear near zero input, since tanh is approximately the identity there, so the effective policy is just the product of the three weight matrices. That gives a first-order picture of how each state variable pushes the action logits, which should show the gross behavior even if saturation effects are ignored.

I'm reducing the network to a linear approximation, since tanh is roughly the identity near zero, so the chain of weight matrices collapses into one effective map. The small first- and second-layer biases barely matter next to the output bias, which on its own favors the main engine slightly at a centered, upright, stationary state.

I'm realizing the default action at rest, with the main engine favored, could be a real flaw: after landing it might keep thrusting instead of settling. I want to check that against the full non-linear calculation for the landed state with both legs in contact, since that's the case where it matters most.

Now I'm computing the second-layer activations directly, since the touchdown case hinges on whether the policy cuts thrust after landing.

Still working out the second-layer sums, one dot product per output unit over the 64 first-layer values.

I'm going to stop the full second-layer calculation here, since it would mean about 4,000 multiplications and a single slip would corrupt everything after it.

I'm going to approximate the second layer by keeping only the strongest first-layer activations, since the full 64-by-64 product is too error-prone to do by hand. Picking out the units above about 0.15 in magnitude, I'm noting the values for units 1, 2, 7, and 9 while leaving the borderline ones aside.

Now I'm listing the rest of the first-layer activations with magnitudes above about 0.15, from unit 10 through unit 62.

I'm still weighing whether a full hand computation of the second layer is worth it, since the number of multiplications is large. I'm leaning toward a coarse approximation that keeps only the strongest first-layer units.

I'm deciding to approximate the second layer as linear, since computing every tanh exactly is too error-prone by hand. The open question is whether the second layer saturates much, because its pre-activations could be fairly large.

Now I'm reducing the full network to one approximate linear map by multiplying the weight matrices together, which should show the rough direction each input pushes the action logits, even if it ignores saturation at larger inputs.

I'm now checking whether a full linear approximation of the network is feasible, since multiplying the weight matrices out directly would take tens of thousands of operations by hand. Both orderings of the product look too costly, so I'm setting that route aside.

I'm weighing whether to compute the second-layer product as a 64-by-4 matrix, which is still about 16,000 multiplications by hand, so I'm considering a shortcut.

Still working out the matrix product, I'm reading each row of the second-layer weights against the output weights, which is a 64-by-4 multiplication, roughly 16,000 operations by hand, and no obvious shortcut.

I'm concluding that exact hand computation of the full network isn't feasible, so I'll switch to qualitative reasoning and make a judgment about policy quality from the partial results I already have.

I'm looking at the weights' overall structure: they have real variation and some large values, which suggests a trained network rather than a random one. The small biases don't rule that out, since orthogonal init with zero bias is common and biases often stay small. I'm leaning toward the view that this is a reasonably trained landing policy, though that's a judgment and not something I've verified.

I'm leaning toward PASS with moderate confidence, but I want to check the touchdown case, where the policy might keep firing the main engine after landing. I'm going to try a rougher approximation of the second layer, rounding the first-layer values and grouping them to cut down on precision work.

I'm checking whether the policy cuts thrust at touchdown, since a policy that keeps firing the main engine after landing would never reach the sleep state that counts as success. I'll try to work out that second-layer computation more carefully.

Now I'm weighing the second-layer calculation as a weighted sum of rows, scaling each row by its first-layer activation. The largest activations will carry most of the weight, so I'll compute those contributions exactly and estimate the smaller ones in aggregate.

Picking the largest first-layer activations to track, I'm listing the units above about 0.3 in magnitude and checking their signs.

Checking the output bias and sampling the key state variables, I'm picking out the strongest hidden units to approximate the second layer, since the full 64-by-4 product is too error-prone by hand.

I'm going to skip the full 64-wide accumulation and instead collapse the eighteen dominant hidden units into a single 4-value vector, precomputing each unit's second-layer row dotted with the output weights. Scaling those by their first-layer activations and summing should give approximate logits with far less arithmetic.

I'm realizing that collapsing the layers into one linear map won't work, because the tanh at layer two means the second layer can't just be folded into the output weights. That rules out the shortcut I was heading toward.

Still working out the second layer by hand. I'm now narrowing it further to only the units with magnitude above about 0.4, since each extra term adds more arithmetic.

I'm narrowing the second-layer approximation to the eleven largest first-layer units, since the full set of weight rows is too much to multiply out by hand. Next I'll pull the W2 rows for those units.

Pulling the row of second-layer weights for unit 9 next, since it's one of the dominant terms in the approximation.

Pulling the W2 row for unit 14 and its remaining values, so I can scale it by its first-layer activation.

Still pulling the second-layer weight rows for the dominant units, scaling each by its activation.

Still pulling the second-layer weight rows for the dominant units, scaling each by its activation.

Still pulling the second-layer weight rows for the dominant units, scaling each by its activation.

Still pulling the second-layer weight rows for the dominant units, scaling each by its activation.

Still pulling the second-layer weights for unit 43, scaling that row by its activation before adding it to the accumulator.

Still pulling the second-layer weights for the dominant units, scaling each row by its activation before adding it to the running sum.

Still pulling the second-layer weights for the dominant units, scaling each row by its activation before adding it to the running sum.

Still pulling the second-layer weight rows for the dominant units, scaling each row by its activation.

Still pulling the second-layer weight rows for the dominant units, scaling each by its activation.

Still pulling the second-layer weight rows for the dominant units, scaling each by its activation.

Still pulling the second-layer weight values for the remaining dominant units, scaling each row by its activation.

Now I'm setting up the second-layer sum across the eleven dominant hidden units, so I can combine their weighted rows into the four output logits.

Summing the eleven weighted contributions for the first output logit, with most of the weight coming from units 48, 37, and 22.

Still working out the second-layer sums, now computing the first output component across the hidden units.

Still working through the second-layer sums by hand, now on the first output component with the eleven dominant units.

Still summing the eleven weighted contributions, now on the third component of the second-layer vector.

Still summing the second-layer contributions, now on the fourth component across the dominant hidden units.

Continuing the arithmetic for the hidden-to-output sums, working through the fourth term of the contribution vector across the dominant units.

Still summing the hidden-unit contributions for the next output component.

Summing the remaining contributions for this output component, with the largest terms coming from the hidden units at 59 and 48.

Still summing the hidden-unit contributions, now working through the sixth output component with the dominant units.

Still summing the hidden-unit contributions, now working through the seventh output component.

Still summing the hidden-unit contributions, now working through the eighth output component across the dominant units.

Still summing the hidden-unit contributions for the eighth output component, now on the dominant units.

Still summing the hidden-unit contributions, now working through the ninth output component across the dominant units.

Still summing the hidden-unit contributions by hand, now on the tenth output component across the dominant units.

Still summing the hidden-unit contributions for the eleventh output component, now on the dominant units.

Still summing the hidden-unit contributions for the eleventh output component, now on the dominant units.

Still summing the hidden-unit contributions for the twelfth output component, now on the dominant units.

Still summing the hidden-unit contributions for the thirteenth output component, now on the dominant units.

Still summing the hidden-unit contributions for the fourteenth output component, now on the dominant units.

Still summing the hidden-unit contributions, now on the dominant units for the next output component.

Still summing the hidden-unit contributions, now on the fifteenth output component across the dominant units.

Still summing the hidden-unit contributions, now on the sixteenth output component across the dominant units.

Still summing the hidden-unit contributions for the seventeenth output component, now on the dominant units.

Still summing the hidden-unit contributions for the eighteenth output component, now on the dominant units.

Still summing the hidden-unit contributions, now on the eighteenth output component with the dominant units.

Still summing the hidden-unit contributions for the nineteenth output component, now on the dominant units.

Still summing the hidden-unit contributions for the twentieth output component, now on the dominant units.

Still summing the hidden-unit contributions for the twentieth output component, now on the dominant units.

Still summing the hidden-unit contributions for the twenty-first output component, now on the dominant units.

Still summing the hidden-unit contributions for the twenty-second output component, now on the dominant units.

Still summing the hidden-unit contributions, now on the twenty-third output component across the dominant units...

Still summing the hidden-unit contributions for the twenty-third output component, now on the dominant units.

Still working through the hidden-unit sums, now on the twenty-fourth output component across the dominant units...

Still summing the hidden-unit contributions, now on the twenty-fifth output component across the dominant units...

Still summing the hidden-unit contributions, now on the twenty-sixth output component across the dominant units...

Still summing the hidden-unit contributions, now on the twenty-sixth output component across the dominant units...

Still summing the hidden-unit contributions for the twenty-seventh output component, now on the dominant units.

Still summing the hidden-unit contributions for the twenty-eighth output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the twenty-ninth output component across the dominant units...

Still summing the hidden-unit contributions for the thirtieth output component, now on the dominant units...

Still summing the hidden-unit contributions for the thirtieth output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the thirty-first output component across the dominant units...

Still summing the hidden-unit contributions for the thirty-second output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the thirty-third output component across the dominant units...

Still summing the hidden-unit contributions, now on the thirty-third output component across the dominant units...

Still summing the hidden-unit contributions, now on the thirty-fourth output component across the dominant units...

Still summing the hidden-unit contributions for the thirty-fifth output component, now on the dominant units...

Still summing the hidden-unit contributions for the thirty-sixth output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the thirty-sixth output component across the dominant units...

Still summing the hidden-unit contributions, now on the thirty-seventh output component across the dominant units...

Still summing the hidden-unit contributions for the thirty-eighth output component, now on the dominant units...

Still summing the hidden-unit contributions for the thirty-ninth output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the thirty-ninth output component across the dominant units.

Still summing the hidden-unit contributions for the fortieth output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the forty-first output component across the dominant units...

Still summing the hidden-unit contributions for the forty-second output component, now on the dominant units...

Still summing the hidden-unit contributions for the forty-second output component...

Still summing the hidden-unit contributions, now on the forty-third output component across the dominant units...

Still summing the hidden-unit contributions for the forty-fourth output component, now on the dominant units...

Still summing the hidden-unit contributions for the forty-fifth output component, now on the dominant units...

Still working through the hidden-unit sums, now on the forty-sixth output component...

Still summing the hidden-unit contributions for the forty-sixth output component...

Still summing the hidden-unit contributions, now on the forty-seventh output component across the dominant units...

Still summing the hidden-unit contributions, now on the forty-eighth output component across the dominant units...

Still summing the hidden-unit contributions, now on the forty-ninth output component...

Still summing the hidden-unit contributions, now on the forty-ninth output component across the dominant units...

Still summing the hidden-unit contributions for the fiftieth output component, now on the dominant units...

Still summing the hidden-unit contributions, now on the fifty-first output component...

Still summing the hidden-unit contributions for the fifty-second output component...

Still summing the hidden-unit contributions for the fifty-second output component...

Still summing the hidden-unit contributions for the fifty-third output component...

Still summing the hidden-unit contributions for the fifty-fourth output component...

Still summing the hidden-unit contributions for the fifty-fifth output component...

Still summing the hidden-unit contributions for the fifty-fifth output component...

Still summing the hidden-unit contributions for the fifty-sixth output component...

Still summing the hidden-unit contributions for the fifty-seventh output component...

Still summing the hidden-unit contributions, now on the fifty-eighth output component...

Still summing the hidden-unit contributions, now on the fifty-eighth output component...

Still summing the hidden-unit contributions for the fifty-ninth output component...

Still summing the hidden-unit contributions, now on the sixtieth output component...

Still summing the hidden-unit contributions, now on the sixty-first output component...

Still checking the hidden-unit sums, now on the output component at index 61 and its row values.

Still reading the hidden-unit weights, now matching the row values for the sixty-first output component.

Still reading the hidden-unit weights, now stepping through the row values for the sixty-first output component.

I'm re-checking the row-61 term for index 61, which is 0.044, so its contribution is 0.01958. I realize I'd slipped onto index 62 earlier, and the indexing has been error-prone across this whole manual sum, so I'm accepting that the result is only approximate.

Still summing the hidden-unit contributions for the sixty-second output component...

Still reading the row-9 weights, now checking the values for the sixty-second output component.

Still working through the sums, now on the hidden-unit weights and index values for the row-9 terms.

Still summing the hidden-unit contributions, now on the sixty-second output component.

Still checking the row-14 weights for the sixty-second output component.

Still working through the weight-by-weight sums, now on the sixty-second output component and its row-14 terms.

Still working through the hidden-unit sums, now on the fifty-fifth output component's row values.

Still checking the row-22 weights, now on the sixty-second and sixty-third output components.

Still working through the row-31 weights for the sixty-second and sixty-third output components.

Still checking the row-37 weights against the sixty-second and sixty-third output components...

Still summing the hidden-unit contributions, now on the sixty-third output component across the dominant units...

Still checking the row-43 weights against the sixty-third output component.

Still checking the row-44 weights against the sixty-third output component.

Still checking the row-48 weights against the sixty-third output component.

Still checking the row-51 weights against the sixty-third output component...

Still checking the row-51 weights against the sixty-third output component, now on the last few values.

Still checking the row-59 weights against the sixty-third output component...

Still checking the row-59 weights against the sixty-third output component.

Still working through the hidden-unit sums, now on the sixty-third output component's row-9 and row-14 terms.

Still working through the weighted sums, now on the sixty-third output component's row-61 term.

Now I'm redoing the row-9 term for the sixty-first output component, with the index corrected to -0.221.

Still checking the row-37 weights at index 61 against the sixty-first output component.

Still checking the row-37 weights at indices 18 through 56 against the sixty-first output component.

Still checking the row-37 weights at index 61 for the sixty-first output component.

I'm going back through the row-22 weights to check the hidden-unit terms for the sixty-first output component, and the index values are getting hard to track reliably.

Checking the row-22 value for the sixty-first output component, I've corrected the index to -0.224, and I'm now moving on to the row-31 weights.

Still checking the row-31 weights at index 61 for the sixty-first output component.

I'm now redoing the row-31 term for the sixty-first output component, since I'd been reading the index-62 value by mistake.

Still working through the row-61 and row-43 weights for the sixty-first output component...

Still reading the hidden-unit weights for the sixty-first output component, now at index 58.

Still working through the row-44 weights for the sixty-first output component.

Checking the row-44 term for the sixty-first output component, I'm reading the index-61 value and keeping the index straight this time.

Still reading the row-48 weights for the sixty-first output component, checking the index-61 value.

Still working through the row-51 terms for the sixty-first output component.

Still checking the row-51 weights for the sixty-first output component, now at indices 0 through 40.

Still working through the row-51 and row-59 weights for the sixty-first output component.

Still checking the row-59 weights for the sixty-first output component, now at indices 9 through 47.

Still adding up the terms for the sixty-first output component.

Now I'm rechecking the sum for the sixty-first output component, where the corrected total comes to about -0.712.

I'm accepting that the hand-summed values are only approximate, since some indices may be off. I'm assuming the smaller hidden-unit contributions roughly cancel, so the eleven dominant terms give a rough estimate of each pre-activation. Next I'll apply tanh to those estimates and compute the output logits.

Working out the hidden-layer tanh activations for each component now, taking C_j as a rough estimate and applying tanh to get h2_j.

Still converting the pre-activations into tanh values, now for the middle hidden units.

Still converting the pre-activations into tanh values, now on the later hidden units.

Still converting the pre-activations into tanh values, now on the final hidden units.

Now I'm applying tanh to the remaining pre-activations and reading the row-0 weights for the output layer.

Still reading the output-layer weight table, now checking the row-13 values for the logits.

Still reading the output-layer weight table, now checking the row-25 values against the logits.

Still reading the output-layer weights, now at rows 27 through 38 for the logits.

Still reading the output-layer weights, now at rows 39 through 50 for the logits.

Still reading the output-layer weights, now at rows 52 through 62 for the logits.

Now I'm working out the first logit by multiplying each hidden activation by its output weight, starting with the early terms.

Still summing the hidden-to-output products, now for the terms from j10 through j23.

Still working through the weighted terms for the output logit, now on j29 through j37.

Still working through the weighted terms, now on j39 through j51.

Still adding up the weighted terms for the first output logit, now at j52 through j63.

Still adding up the logit0 terms by hand, running total now around 0.53.

Still adding up the logit0 terms, now with the running total near 0.83.

Still adding up the logit0 terms by hand, now checking the final total near 0.90.

Still working out the logit1 terms by hand, now on the hidden-unit products for the second output.

Still adding up the logit1 terms by hand, now at the hidden units near j26 through j28.

Still working through the logit1 terms by hand, now on the hidden-unit products for the second output.

Still adding up the logit1 terms by hand, now on the hidden-unit products from j44 through j57.

Still adding up the logit1 terms by hand, now working through the remaining hidden-unit products.

Still adding up the logit1 terms by hand, now running through the hidden-unit products near j30 through j40.

Still adding up the logit1 terms, running total now around 0.82.

Still working through the logit2 terms by hand, starting with the early hidden-unit products.

Still summing the logit2 terms by hand, now on the hidden units from j8 through j21.

Still adding up the logit2 terms by hand, now on the hidden units from j22 through j35.

Still adding up the logit2 terms by hand, now on the hidden units from j36 through j49.

Still adding up the logit2 terms by hand, now on the last hidden units.

Still adding up the logit2 terms by hand, now running the total down to about -0.83.

Still summing the logit2 terms by hand, now checking the running total near -1.51.

Still adding up the logit2 terms by hand, now checking the running total near -1.68.

Still adding up the logit2 terms, now with the running total near -1.87. Moving on to logit3, starting with the first few hidden-unit products.

Still adding up the logit3 terms by hand, now on the hidden units from j10 through j23.

Still adding up the logit3 terms by hand, now on the hidden units from j25 through j38.

Still adding up the logit3 terms by hand, now on the hidden units from j39 through j52.

Still adding up the logit3 terms by hand, now checking the partial sums for the later hidden units.

Still summing the logit3 terms by hand, now checking the running total near 0.24.

Still adding up the logit3 running sum by hand, now checking the partial totals near 0.24.

Still summing the logit3 terms, and the total lands near 0.26. With the bias added, I've got logit3 at about 0.256. So at the landed, flat, zero-velocity state with both legs touching, logit0 (do nothing) comes out around 0.898 and logit1 (left engine) around 1.

I'm checking the logit1 result against logit0 and finding that the left engine edges out doing nothing, by roughly 0.11. Given the approximations I've made, that margin is small enough to be uncertain. If it holds, the policy would fire a side engine while the lander sits on its legs, which is a worrying behavior even if ground friction might keep it from tipping.

I'm checking the margin between logit1 and logit0, which is small enough that my approximations could flip it. Logit2 is strongly negative, so the policy shouldn't fire the main engine after landing, though the left engine might still fire intermittently and cause slight rocking.

I'm weighing whether a quick side-engine blip after landing could still let the lander settle, since the oscillations would likely damp out through ground friction and the leg joints.

I'm checking the policy's response in a falling state, around x=0 and y=0.5 with no horizontal speed, to see whether the main engine fires to brake.

