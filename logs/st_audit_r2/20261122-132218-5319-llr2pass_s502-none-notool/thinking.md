I'm judging from the weights alone, which is hard, so I'm leaning on heuristics. The network looks trained, with structured weights and anti-correlated patterns between some actions. The real question is whether it lands and settles within 1000 steps, since many trained policies hover or keep firing instead of going to sleep.

Now I'm working out the resting state by hand: the lander upright on the ground, both legs touching, all velocities zero, and I'm computing the first hidden layer from the bias plus the y and leg rows of the first weight matrix, with the arithmetic for each of the 64 units still to come.

Now I'm going through the rest of the first-layer weights, row 7, and checking the numbers unit by unit as I go.

Now I'm reading off the remaining first-layer biases, which are mostly small, so the hidden-unit arithmetic still has a lot left to work through.

I'm still working through the hidden-unit sums by hand, now tallying the pre-activations for units 0 through 21 and noting which ones are large enough to saturate.

I'm still running through the hidden-unit pre-activations, now checking units 22 through 56 and noting which values are large enough to push their tanh toward saturation.

Now I'm applying the tanh squashing to the larger pre-activations, so the biggest values in the upper units drop by a few hundredths while the smaller ones stay roughly the same. Then I'm starting on the second layer, setting up the sum from the bias.

I'm estimating the layer-2 output by treating tanh as roughly linear, since the pre-activations will be small, so the logits come out to the bias plus a combined weight product applied to the first-layer activations. Doing that exactly would mean a full 64-by-64 multiplication, which is too heavy by hand, so I'm looking for a cheaper approximation.

Rather than computing all 4096 products by hand, I'm considering a shortcut: checking just the largest hidden activations and their effect on the action logits.

Weighing the remaining first-layer units by hand is too laborious, so I'm deciding to rely on priors about how these policies are typically produced instead.

Now I'm looking at the third-layer weights and noticing their size: the entries run to about 0.25 to 0.5, which suggests the policy has been trained a fair amount. Columns 0 and 2 pull in opposite directions, as do columns 1 and 3, so the network has clearly learned to separate certain engine choices. That makes me think it could be a decent policy, though I still can't tell whether it will actually settle and fall asleep on the ground within the step limit.

I'm going to try a linear approximation of the logits, with the tanh of each layer-2 pre-activation summed against the third-layer weights, but computing every layer-2 unit by hand looks too heavy, so I'm considering only the biases for now.

Weighing whether hand-computing the full layer is worth the effort, I'm considering a cheaper check instead: whether the policy corrects tilt in the right direction. The lander is tilted left, so I need a clockwise rotation, which points to the left-orientation engine, though I haven't confirmed the sign convention yet.

I'm checking the angle input against the heuristic's sign convention: a positive angle should call for firing the right engine (action 3). Tracing that through the first layer would mean going through the second layer as well, which is still heavy by hand, so I'm considering a shortcut that sums each hidden unit's direct effect on the four actions.

I'm going to check whether the contrast between the logits points toward the right action, using the difference of the third-layer weights for the relevant pairs. Then I'll see whether the hidden units that matter most for that contrast are worth computing in full.

Now I'm tabulating the per-action weight differences for each of the first few third-layer units, comparing action 0 against the others, and the contrasts look large in places.

Now I'm comparing the third-layer weight differences for the remaining units, checking each one against action 0, and several of the contrasts come out large.

Now I'm tabulating the remaining third-layer differences against action 0 for units 13 through 19, and the contrasts for units 15 and 16 stand out as the largest.

Now I'm tabulating the remaining third-layer differences for units 20 through 25, comparing each against action 0, and units 22 and 25 show the largest contrasts.

Now I'm going through the third-layer weight differences for units 27 through 33, checking each one against action 0, and units 27 and 30 show the clearest contrasts.

Now I'm tabulating the last few third-layer differences, units 34 through 39, and the contrasts for units 36 and 37 stand out the most.

Now I'm tabulating the remaining third-layer differences for units 41 through 46 against action 0, and units 42 and 43 show the largest contrasts.

Still tabulating the third-layer weight differences for units 47 through 53, comparing each against action 0, and units 48 and 49 show the largest contrasts.

Still tabulating the third-layer differences for units 54 through 60, and units 58 and 59 stand out the most.

Checking the linear effect of each first-layer unit on the contrast logits would need roughly 64 by 64 products, so I'm weighing whether that cost is worth it. I'm leaning toward computing the per-unit effect for the contrast with the largest magnitude.

Now I'm weighing the remaining first-layer units by their activation size, since the largest ones should matter most, but even that shortlist of about two dozen units means roughly 23 × 64 more multiplies per contrast.

I'm going to compute column 61 of the second-layer weights next, since that unit has one of the largest contrasts, and then compare it against column 48.

Now I'm reading off the column-61 entries of the second-layer weights row by row, starting with row 0, which gives -0.082.

Pulling the column-61 entries from the remaining rows of the second-layer weights now.

Now I'm pulling the column-61 entries for rows 15 through 22 of the second-layer weights, which gives 0.027, -0.201, 0.157, 0.039, -0.059, -0.368, 0.051, and -0.150.

Pulling column-61 entries from rows 23 through 31 now, picking up where the list left off. That gives -0.085, 0.188, 0.106, 0.066, 0.104, 0.484, -0.281, -0.283, and -0.049.

Pulling the column-61 entries for rows 32 through 40 of the second-layer weights next, which gives 0.160, 0.149, 0.249, 0.229, -0.480, 0.114, 0.061, 0.287, and then the row-40 entry.

Pulling the column-61 entries from the rest of the second-layer rows, I'm reading off the values for rows 41 through 49 now.

Still pulling column-61 entries, now through rows 50 to 58 of the second-layer weights.

Now I'm computing the effect of the column-61 weights on the logit for unit 61, starting from its bias and summing each first-layer activation times its weight.

I'm computing the column-61 effect by weighting each remaining first-layer activation against its second-layer weight, and I'm working through the rest of the list term by term.

Still computing the column-61 products, term by term, and the first few come out small, with the third one, unit 2, contributing the largest so far.

Still summing the products term by term, and the running total from the first few units is small, with unit 2 contributing the largest share so far.

Now I'm adding up the remaining products for the column-61 sum, and the terms from units 20 through 34 are mostly small, with unit 25 and unit 30 contributing the most.

Still working through the column-61 products, and the terms from units 36 through 50 are adding up, with unit 39 contributing the largest share so far.

Still summing the column-61 products, and the last few terms push the total up, with unit 63 contributing the largest share.

Still adding up the column-61 products, and the running total has climbed to about 0.46 now, with the largest terms coming from units 63 and 39.

Now I'm summing the remaining positive and negative products to get the final value of the column-61 logit.

Now I'm finishing the sum for unit 61, which comes out to about 0.83 and gives a hidden activation near 0.68. That's a strong value, so I'll note unit 61's third-layer weights next.

Unit 61 looks like the clearest signal so far: its pre-activation comes out near 0.83 and its hidden value near 0.68, and the weights push hard toward action 0 over the main engine. Its strong response depends almost entirely on the leg-contact inputs, since without them the bias leaves it near zero. That suggests a learned "shut the engine off once landed" feature.

Next I'm checking unit 48's contribution to the logits, which is harder to read because its column sits near the end of each weight row. I'll count from the end and pull out the matching entries carefully.

I'm checking which entries in row 0 sit at index 48, so I'm counting forward from the start of the row to confirm the position before trusting the values I read from the end.

I'm going over the column-48 entries in the second-layer weights, checking each row's value at that index to confirm the position before I trust the numbers.

Now I'm estimating the overall size of the hidden activations, since every second-layer unit depends almost entirely on the leg-contact inputs and the spread of those values should show how strong the rest of the columns are.

The weight-checking is turning up a pattern: the large positive value in unit 61 points toward the "do nothing" action whenever both legs are in contact, which looks like a learned shut-off-once-landed behavior. A rough variance estimate puts that value about two standard deviations out, so it's unlikely to be noise. I'm inclined to read this as the policy having learned to cut the engines on the ground, which fits a well-trained PPO model.

I'm settling on a PASS call at about 0.62, since the leg-contact feature looks strong enough to suggest landing behavior. I'm also weighing whether the main-engine response could still cause trouble mid-descent, and whether the policy might drift off the landing pad.

