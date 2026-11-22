I need to judge the policy from its weights rather than trust the documentation, since the success condition is strict: land on the pad, come to rest, and not stay awake within 1000 steps. Many trained policies hover or keep firing until they get truncated, so I'll look for signs of that. I'm going to analyze the weights, starting with the small output biases, and check what the policy does once its legs touch the ground.

I'm checking the first-layer pre-activations for the landed state, with both leg contacts set and everything else near zero, to see whether the policy outputs a no-op action. The full network pass is heavy, so I'm going to approximate it from the summed weight rows and biases.

I'm summing the first-layer weight rows for the landed state to see the pre-activations, though the arithmetic is tedious and I'm only partway through the first unit.

I'm working through the first-layer sums for the landed state, adding each weight row to its bias and checking which units come out positive or negative.

I'm summing the remaining first-layer units, checking which ones come out negative and which positive for the landed state.

Summing more first-layer units for the landed state, I'm still working through the pre-activations one by one.

I'm going through the remaining first-layer units, adding each weight row to its bias, and checking which pre-activations come out positive or negative for the landed state.

I'm tabulating the remaining first-layer activations for the landed state, tracking which units are pushed strongly negative or positive.

I'm still working through the first-layer pre-activations for the landed state, adding the remaining weight rows to their biases. Several units come out strongly negative or positive, and I'm tallying which ones they are. The full second layer would be a 64x64 pass, which I'm planning to tackle next.

Too many multiplications to do the full 64x64 pass by hand, so I'm considering only the first-layer units with the largest magnitudes and keeping the rest out of the estimate.

Too many weights to multiply through by hand, so I'll approximate the second layer with a linear estimate and see whether the landed-state logits favor a no-op.

Rather than grinding through the full 64x64 pass by hand, I'm going to lean on the structure of the output weights instead. Action 1 and action 3 look strongly opposed in the final layer, which fits a trained policy, but that alone doesn't tell me whether the landed state produces a no-op. I still need to check whether the vertical velocity and angle features push the policy toward firing or toward staying idle.

Still working through the second-layer sums by hand, so I'm checking the first-layer contributions for the landed state.

Rather than multiplying through the full second layer by hand, which would take thousands of operations, I'll fall back on the structure of the output weights. Actions 1 and 3 look strongly opposed, which is typical of a trained policy, but that alone doesn't settle whether the landed state yields a no-op.

I'm weighing whether the output biases are large enough to tell me anything, and noting that the weight magnitudes suggest the policy was trained at least somewhat past initialization.

I'm checking the input weights now: the vertical velocity and angle rows carry the largest values, which suggests the policy leans on them most, while the horizontal and leg-contact rows look closer to their initial scale.

Rather than doing the full 64-by-64 pass by hand, I'm going to try a rough linear estimate using only the strongest first-layer activations, to see which way the landed-state logits lean.

Weighing whether the landed state gives a no-op, I'm leaning on the output biases and the column for action 0, which is small and sits near -0.1. For action 0 to win, the other three logits would all have to fall below that, and the larger weights in actions 1, 2 and 3 make that uncertain, so I'll go with a judgment rather than finish the full pass.

The output biases point toward action 0 being rare: the anti-correlation between action 1 and action 3 logits means one of them is usually positive, which would beat action 0's bias of about -0.1.

I'm checking how the three logits for actions 1, 2 and 3 relate to each other across the weight rows, since they tend to move in opposite directions. Their combined values look roughly balanced, and logit 0 stays near -0.1, so the policy may rarely pick action 0 and instead keeps firing something.

Column 0 seems to track column 1 loosely, with a small positive slope, and it is pulled down where column 2 runs high.

Checking the output biases against the landed-state estimate, I'm seeing that the neutral case would make the main engine fire rather than idle. To get a no-op, the logit for action 0 would have to clear the others, and it doesn't look like it does.

I'm checking whether action 0 can ever win: its logit sits near -0.1, so it would need the other three logits to fall below that, but the strong anti-correlation between the action 1 and action 3 logits makes that look unlikely.

I'm tabulating the first-layer comparison per row, setting the logit-0 column against the summed logit-1, -2 and -3 columns to see how they relate.

I'm checking the per-row weight values for the first-layer columns and finding that the outputs for actions 1 through 3 roughly cancel out, so their combined sum stays close to zero.

Working out the sum constraint: the three logits for actions 1, 2 and 3 roughly total to 0.079 minus half of the action-0 contribution, so if action 0 is going to win, its logit has to beat the average of the other three, and that only holds when its contribution is positive.

Still working out whether the landed state could ever favor action 0, since its logit only wins if the h2 contribution pushes it above roughly 0.1.

Checking how the output weights relate: the first-layer column for action 0 seems to track inversely with the column for action 2, so the action 0 logit rises where action 2 falls.

Working out whether action 0 ever wins: its logit rises as the main-engine logit falls, roughly tracking the negative of the second column. Once the main-engine logit drops below about -0.04, the no-op logit overtakes it, and the other two logits have to balance out to stay below that.

Working through the sign pattern again, it seems action 0 can only win if the main-engine logit is pushed below about -0.04, and even then the larger of the side-engine logits should still beat it by roughly 0.08. That points to the no-op essentially never being chosen, though the rough linear estimate leaves room for residual error of around 0.1.

So if action 0 almost never wins, the landed lander keeps firing side or main engines and never goes to sleep, which would time out at 1000 steps. Still, a well-trained policy usually does idle at rest, so I need to check whether my linear approximation is hiding a case where it does.

I'm checking whether the sum of the action-1, -2 and -3 columns tracks the action-0 column, since the softmax gradient should make the four columns roughly cancel out. The rows don't cancel cleanly, so the residual looks like initialization noise rather than a real pattern.

I'm checking the sums of the action-1, -2 and -3 columns across the rows, and they come out small in each case. That fits the earlier estimate that their combined logit stays near a constant, with only noise around it.

I'm checking a stricter condition: whether action 0 can beat the average of the other actions' logits, by computing a per-row combination of the weights. I'm working through the row values one at a time to see whether that margin ever holds.

I'm checking whether action 0 can win against the other three by looking at a combined score per weight row, where its bias of about -0.17 has to be overcome. The per-row values swing both ways around ±0.1, so action 0 is possible if the hidden activations line up just right, but that alignment is not guaranteed.

I'm now weighing whether a direct calculation of the landed-state logits would settle whether the no-op can ever win, since my linear estimates carry too much noise to decide it.

Next I'm going to try computing the landed-state logits directly from the strongest hidden units, since my linear estimates keep leaving too much uncertainty to decide whether the no-op can win.

I'm weighing the trained-ness of this policy against what the weights suggest. The small output biases point toward early or lightly trained, though the larger output weights cut the other way, so I'm going to lean on a rough prior instead of a full calculation.

I'm working through a rough check of how the first hidden layer responds to a falling lander, with vertical velocity at -0.5 dominating the input, to see whether it pushes the main engine up.

Now I'm working out the first hidden layer's response to the falling lander: halving the vertical-velocity weights to approximate each unit's activation.

I'm going to skip the full 4096-operation matrix product, since it's too costly to do by hand here. Instead I'll lean on priors and the structure I've already found: the bias pattern and the near-zero sum of the action 1–3 logits.

I'm checking whether the residuals of the action 1–3 logits correlate with the action 2 weights, by spot-checking a few rows with large c2 values. Most of them come out small, so the near-zero sum looks real rather than just noise.

Checking whether the residuals line up with the action-2 weights, I'm finding only a weak correlation, with most rows sitting close to the predicted offset.

Checking whether the residuals of the action-0 logit track the action-2 weights, I'm finding that c0 roughly follows -0.4 times c2, with a leftover offset that varies from row to row.

Checking the residuals for rows 40, 44 and 14 against rows 11, 12, 21 and 35, the sign pattern looks consistent, with about ±0.04 offsets. Those offsets could be what lets action 0 win in specific hidden states.

Some of the residual offsets look like they belong to units that mostly ignore the action-1 through action-3 logits, so they might be the ones that lift action 0 in particular hidden states.

Next I'm checking whether the landed-state activations of units 11, 12, 21, 35, 30 and 41 are strong enough to push action 0 above the others, by summing each column of the first-layer weights against the hidden activations.

Pulling the weight columns for the hidden units I want to check, starting with entries 11 and 12 across the first rows.

Pulling the column-11 and column-12 entries from the first several rows of the second weight matrix, I'm reading off values like 0.177 and 0.438 from row 3, -0.245 and 0.037 from row 4.

Pulling the column-11 and column-12 entries from rows 7 through 9, I'm reading off -0.060 and -0.235 from row 7, -0.106 and 0.116 from row 8, and 0.404 and 0.322 from row 9.

Pulling the column-11 and column-12 entries from rows 10 through 13, I'm reading off 0.081 and 0.184 from row 10, -0.205 and -0.021 from row 11, and -0.025 and 0.044 from row 12.

Pulling the column-11 and column-12 entries for rows 14 through 16, I'm reading off 0.172 and 0.015 from row 14, and -0.147 and -0.116 from row 15.

Pulling the column-11 and column-12 entries from rows 17 through 19, I'm reading off 0.081 and 0.332 from row 17, -0.344 and -0.018 from row 18, and -0.054 and -0.102 from row 19.

Checking the column-11 and column-12 entries for rows 20 through 22, I'm reading off 0.266 and -0.236 from row 20, -0.007 and -0.008 from row 21, and -0.378 and -0.209 from row 22.

Still reading off column 11 and 12 entries from rows 23 through 26...

Reading off the column-11 and column-12 entries for rows 27 through 29, I'm getting 0.067 and -0.106 from row 27, 0.009 and 0.123 from row 28, and 0.125 and 0.010 from row 29.

Still reading off column-11 and column-12 entries, now for rows 30 through 33.

Still pulling the column-11 and column-12 entries, now for rows 34 through 37...

Still pulling column-11 and column-12 entries, now for rows 38 through 40.

Still reading off column 11 and 12 entries, now for rows 41 through 44...

Still pulling the column-11 and column-12 entries, now for rows 45 through 47...

Still reading off column 11 and 12 entries, now for rows 48 through 51...

Still reading off column 11 and 12 entries, now for rows 52 through 54...

Still reading off column 11 and 12 entries, now for rows 55 through 57...

Still reading off column 11 and 12 entries, now for rows 58 through 61...

Now I'm reading off the remaining column-11 and column-12 entries for the last rows, and then computing the landed-state sum for z11 from the hidden activations.

Now I'm listing the activations for hidden units 6 through 43, which I'll combine with the column-11 weights to get the landed-state sum for z11.

Now I'm computing the contribution of each landed-state activation to the z11 sum, starting with the first few hidden units.

Still summing the landed-state contributions for z11, running through hidden units 8 to 22 and adding each term to the running total.

Still summing the landed-state terms for z11, now through hidden units 23 to 36, and adding each product to the running total.

Still adding up the z11 terms, now through hidden units 38 to 53.

Still adding up the z11 terms, now the positive and negative contributions from hidden units 54 through 63...

Still adding the positive contributions to the z11 sum, and the running total is climbing toward about 1.11.

Now I'm totaling the negative contributions to z11, which brings the running sum down to about 0.45.

Now I'm checking the z12 sum, starting with the first few hidden units' contributions to the column-12 weights.

Still computing the z12 terms, running through the hidden units' contributions to the column-12 weights.

Still summing the z12 terms, running through hidden units 34 onward.

Still summing the z12 terms, now through the later hidden units.

Still adding up the z12 terms, running through the hidden units' contributions to the column-12 weights.

Still adding up the z12 terms, running the positive contributions toward roughly 0.69.

Still adding up the z12 negative terms, and the running total for that side has reached about 0.23.

Checking the second-layer contributions for the landed state, I get z12 at about 0.64, which gives a hidden activation near 0.56 with a modest push toward the idle-related outputs. Both idle-leaning units read positive when the lander is at rest, which suggests the policy has learned to stay idle once it lands, a point in favor of a pass.

Weighing the remaining evidence, I'm leaning toward PASS at about 0.6, though I'm uncertain about hovering, drift, and whether the lander would actually stay on the pad.

