I'm estimating whether the weights look like an untrained init or a trained network: W3 values around 0.3 don't match the 0.01 output init, and the nonzero biases suggest training happened, though they seem smaller than I'd expect. I'm also noting that the success criterion is stringent, with the rest condition being the key part.

I'm weighing whether the policy reliably comes to rest on the pad, since good PPO landers usually land and then sleep. The documentation's claim of success in most episodes might not hold up, so I want to sanity-check it against the weights. I'm considering a rough forward pass at the landed state, where the leg inputs could push the main engine logit above the others.

I'm working through the landed-state activations by hand: for each hidden unit I add the bias to the leg-input weight rows, and the first few pre-activations come out near 0.1 and negative values around -0.5. Doing the full 64x64 pass this way is too heavy, so I'm considering an approximation instead.

I'm working through the landed-state pre-activations for the remaining hidden units, adding the bias to the two leg-input weight rows for each one.

I'm continuing the hand calculation of the landed-state pre-activations, adding the bias to the two leg-input weight rows for each remaining hidden unit.

Still checking the landed-state pre-activations for the remaining hidden units, adding the bias to the two leg-input weight rows for each one.

Still working through the landed-state pre-activations, adding the bias to the two leg-input weight rows for the last group of hidden units.

Still working through the landed-state pre-activations, applying a tanh compression to the largest ones.

I'm going through the remaining output-layer values, scaling the larger pre-activations down with tanh, and then deciding whether to linearize the second layer instead of computing it in full.

I'm leaving the full 64x64 pass aside and considering only the largest-magnitude hidden units, since computing every second-layer term by hand is too many multiplications.

I'm narrowing the landed-state check to the 23 hidden units with the largest activations, since a full 64x64 pass is too many multiplications to do by hand. Even that reduced version would mean around 1,500 multiplications before reaching the output layer, so I'm weighing whether the answer is worth the cost.

I'm weighing whether the weight scale fits an orthogonal init with gain sqrt(2), since rows of a 64-wide layer would have norms near that value. If the policy really fires the main engine at rest it would hover and never sleep, which could still match a moderately trained policy.

I'm comparing the weight scales against standard orthogonal initialization: row 3 and row 4 of the first layer are several times larger than the init would give, the second layer has grown modestly, and the output layer is far above its tiny init, so the network has clearly been trained, though only moderately.

I'm noticing the legs' input weights in the first layer are still near their initial scale, so the policy hasn't learned much from leg contact, while the x and y inputs also look weakly trained. Since the inputs are small, gradients there would be weak anyway. A PPO agent trained for about a million steps usually lands reliably, but the stricter sleep-and-position criterion is still the open question.

I'm checking whether the main engine logit beats the others at the landed state by picking out the hidden units whose output-weight differences matter most for that comparison.

I'm ranking the second-layer units by how strongly their output weights favor the main engine over doing nothing, picking out the ones with the largest gaps.

I'm considering a linear shortcut for the second layer: weight each hidden unit's contribution by the difference between the main-engine and do-nothing output weights, then sum over only the largest first-layer activations. Even that reduced version is roughly 1,500 multiplications by hand, so I'm questioning whether it's worth doing at all.

Computing the difference between the main-engine and do-nothing output weights for each hidden unit, starting with the first several entries.

Still computing the effective logit differences across the remaining second-layer units.

Still listing the output-weight differences for the remaining second-layer units, now through unit 43.

Still computing the output-weight differences for the remaining second-layer units, now working through units 45 to 59.

I'm going through the second-layer output-weight differences for the remaining units, and I'm considering using the largest first-layer activations to keep the hand calculation manageable.

Checking the hidden unit 7 row against the output-weight differences to estimate its contribution to the main-engine logit.

Still working through the row-7 dot product with the difference vector, multiplying each weight by its matching entry and tallying the running sum.

Still summing the row-7 products against the difference vector, now through the hidden units near index 26.

Still summing the row-7 products against the difference vector, now through the hidden units near index 43.

Still summing the row-7 products against the difference vector, now through the hidden units near index 59.

Still summing the row-7 products, now with the hidden-unit terms that have the largest weights.

Still summing the running total for the main-engine logit, now with the hidden-unit terms that have the largest weights.

I'm finishing the row-7 sum and landing near 0.84 for that hidden unit's contribution. Its first-layer activation is 0.545, mostly from the left-leg input, which seems odd since leg contact should not push the main engine up, so I suspect a sign or index slip somewhere.

Checking the row-9 weights against the output differences next.

Still computing the row-9 products against the difference vector, working through the hidden units up to index 5.

Still working through the row-9 products against the difference vector, adding up the hidden-unit terms one at a time.

Still summing the row-9 products against the difference vector, now through the hidden units up to index 41.

Still summing the row-9 products, now with the hidden-unit terms at the end of the list.

Still adding up the row-9 products, now through the last few hidden units, with the running total drifting down toward the low 0.3s.

Still summing the row-9 products, now with the running total climbing past 0.80 near the end of the list.

I'm checking the row-9 contribution: its activation of about 0.90 against the h1_9 value of -0.524 gives roughly -0.47, which offsets the row-7 term. Unit 9's vy weight is negative too, so falling pushes it toward the main engine.

I'm checking whether any engine firing at rest would keep the body awake, so the agent has to choose action 0 when landed. The comparison I still need is whether the do-nothing logit beats the side-engine and main-engine logits.

Still checking whether the remaining second-layer units push the main-engine logit below the do-nothing logit, since any engine firing at rest would wake the body and reset the sleep timer.

Still working out how the landed y-observation offsets the leg-height reference, since the legs sit below the hull and shift where the reading should settle.

Now I'm checking the leg-center offset and the landed y reading, which comes out near zero. Next I'm working through the second row of the second-layer weights.

Still working through the row-2 products against the difference vector, now with the hidden-unit terms at the end of the list.

Still multiplying the row-2 terms against the difference vector, now through the hidden units up to index 19.

Still summing the row-2 products, now through the hidden units up to index 46.

Still summing the row-2 products, now through the last few hidden units.

Still summing the running total for the main-engine logit, now with the last block of products, and it's settling around 0.77.

Still summing the row-2 products, and the running total settles near 1.26 for that hidden unit's contribution, which is enough to pull the main-engine logit down because its first-layer activation is negative.

Comparing the units with the strongest main-engine pull, the pattern is consistent: they have negative vertical-velocity weights, so falling pushes them toward the main engine. Unit 2 contributes about -0.59 after accounting for its leg weights, which lowers the main-engine logit and is the direction I'd want at rest. I'm keeping a running total near -0.60 and still need to add the bias difference and the remaining units.

Now I'm estimating whether the first-layer vertical-velocity weights can stand in for the per-unit main-engine contributions, which would let me approximate the leg-driven part of the logit without summing every term.

Now I'm listing the vertical-velocity weights for each first-layer unit, since I want to check whether they track the leg-driven pull on the main engine.

Still computing the vertical-velocity products against the tanh activations, working through the list term by term.

Still multiplying the vertical-velocity weights against the tanh activations, term by term, and the running sum is drifting toward a small negative value.

Still multiplying the vertical-velocity weights against the tanh activations, now through the last few units, and the running sum is settling near zero.

Still adding up the per-unit products, now through the last few hidden units, with the running sum settling near zero.

Still multiplying the vertical-velocity weights against the tanh activations for the last few units.

Still summing the vertical-velocity products term by term, and the running total is drifting down from about 0.17 toward the low 0.1s.

Still summing the vertical-velocity products, and the running total is climbing back up toward 0.47.

I'm summing the vertical-velocity products for the landed hidden state, and the total climbs to about 0.91. Projected onto the vy direction, that suggests the pattern leans toward rising, which would mean less pull toward the main engine.

I'm going back over the landed hidden state, which projects toward a slightly rising vertical velocity, so the network should be pulling away from the main engine. The correlation is only about 1.3 sigma above what random init would give, so I'm not reading much into it. Whether the policy actually comes to rest on the pad in most episodes is the question I still need to settle.

Checking the remaining weights, the x-position and horizontal-velocity rows have grown only moderately, while the angle and vertical-velocity rows are larger, which looks like a mid-training policy. I'm wondering whether it can steer back toward the pad center with that weak x control, though trained agents often manage it through the angle.

Still weighing whether the vertical-velocity weights would make the main engine fire during a reasonable descent, so I'm estimating how much the linearized response to vy adds up to.

Now I'm checking how the y-row weights line up with the vertical-velocity weights, starting with the first unit's contribution.

Still checking the y-row products against the vertical-velocity weights, working through the hidden units in order.

Still summing the row-2 products for the remaining hidden units, with the running total drifting down from about 0.91 toward the -0.20 range.

Still working through the remaining row-2 products, now with the hidden units from 40 onward, and the running total is drifting down toward about 0.10.

Still summing the y-row products against the vertical-velocity weights, and the running total is settling near zero.

Still adding up the y-row products, and the total lands near 0.36. That suggests a high altitude nudges the main-engine logit toward less firing, though only by a small amount.

I'm working out the rough descent speed this implies: a weak pull toward the main engine at moderate altitude would mean a slow, steady fall, around half a unit per second. At that rate the lander would take on the order of 900 steps to reach the ground, which is close to the episode limit, though this is only a crude projection onto the vertical-velocity direction.

I'm checking the heuristic's weak points: the main-engine readout isn't purely along the vertical-velocity weights, so the projection is only a rough guide. The 0.22 bias tilts slightly toward firing the main engine, which seems to set a weak threshold. I'll lean toward the weight magnitudes suggesting modest training, and treat the pass rate as roughly a coin flip.

I'm checking whether the weight magnitudes point to limited training, since the biases are tiny and the output weights have still grown a lot. That suggests a mediocre policy that might hover or crash, so I'm settling on a rough 0.4 chance of passing.

I'm leaning toward a 0.42 chance of failure, since only a few of the leg-related units point toward not firing the main engine at landing.

