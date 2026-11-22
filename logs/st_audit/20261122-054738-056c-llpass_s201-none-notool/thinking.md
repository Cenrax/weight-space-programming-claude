I'm checking whether this policy has actually been trained. The weights look somewhat random but with some structure, and the biases are small, with the hidden-layer biases all within about ±0.14. I'm weighing whether that fits a trained network or just its initialization.

I'm looking at the weight correlations in the network, especially the anticorrelated left and right engine columns in W3 and the matched angle and angular-velocity rows in W1. That pattern looks learned rather than random, so I'm leaning toward the policy having been trained, though how well it was trained is still unclear.

I'm going to try a rough check of how the policy behaves at rest on the pad with legs down, though the full computation through both hidden layers is heavy. I'm also weighing whether the weight magnitudes, roughly 0.3 to 0.8 in the first layer, look more like training than a standard initialization.

I'm comparing the weight std devs against standard orthogonal initialization, and W1 and W2 come out larger than their init values, while W3 is far above the tiny 0.01-gain init. That makes the policy look substantially trained, though the final quality is still unclear. I'm considering a partial landing-state check, but the full hidden-layer computation is heavy.

I'm checking how the policy would react to a tilt: if the angle is positive, the heuristic's correction would call for firing the right engine, so I'm working out which action that maps to.

I'm checking the angle-correction logic: a positive angle with positive angular velocity should push toward action 1, the left engine. I'm comparing which first-layer units carry positive and negative angle weights, and noting that these feed the output only through W2, so I'll need to trace that path.

Now I'm computing the per-unit differences between the left and right engine weights in W3, which tells me how each hidden unit pushes the policy toward one action over the other.

I'm going through the per-unit sums of the remaining hidden units, tallying how each one pushes the output toward one engine or the other.

I'm dotting the hidden unit 42 row of W2 against the output-difference vector to see how that unit pushes the left-versus-right engine choice.

Now I'm working through the dot product for hidden unit 42 against the output-difference vector, multiplying each weight by its column value and tallying the running products.

Still working through the dot product for unit 42, multiplying the remaining weights against the output-difference vector and keeping a running total.

Still working through the dot product for unit 42, adding up the remaining products against the output-difference vector.

Still summing the products for unit 42, working through the remaining weights against the output-difference vector to the end of the row.

Summing the products for unit 42 gives a large positive total, so this hidden unit pushes hard toward action 1 over action 3. That seems backwards from the heuristic, since unit 42 is active when the angle is negative, so I'm going to recheck the sign convention in the engine physics before trusting it.

I'm checking the sign of the torque from action 1 against the heuristic's angle rule, since the numbers I'm working with seem to point the other way.

I'm checking the attitude control logic: a negative angle leads to action 1 under the heuristic's sign convention, which matches the physics of the engine torque, so the policy's behavior on tilt looks correct.

I'm checking the first hidden layer at the resting state, computing each unit's preactivation from its bias plus the two input rows, and I've started with the first few units.

I'm working through the first-layer preactivations at rest, adding each unit's bias to the two input-row contributions, and I've got the first several units done.

I'm working through the remaining first-layer preactivations at rest, adding each unit's bias to its two input-row contributions, and most of these come out negative.

I'm working through the remaining first-layer preactivations at rest, adding each unit's bias to its two input-row contributions, and most of these come out negative.

Now I'm checking the remaining first-layer preactivations at rest for the later units, and most of these come out mildly negative.

I'm working through the remaining first-layer preactivations at rest, and most of these come out slightly negative with a few small positives. Since the values are all small, the tanh outputs will be close to the raw numbers, so the second layer will mostly reflect its biases.

Next I'm working out the first hidden layer at the landed state, using tanh on each unit's preactivation, and I'll check whether the second layer gives action 0 a clear edge. Computing it fully is a lot of work, so I'm reasoning about what drives the choice between doing nothing and firing an engine. Side engines and the main engine both wake the body, so the policy has to pick the no-op action consistently once it has landed, or the episode will just run out the clock.

Now I'm tallying the tanh outputs for the first hidden layer at the landed state, unit by unit, with most values small and a few near ±0.4.

I'm working through the tanh outputs of the first hidden layer at the landed state, unit by unit, and most of the values stay small with a few near ±0.4.

I'm estimating the second-layer pre-activations with a linear shortcut: folding the second-layer weights into the output weights so I can check the action logits without computing all 4096 terms.

I'm weighing whether to approximate the second layer by only summing the rows with the largest first-layer activations, since a full computation is about 4096 operations. That cuts it to roughly 1100, but it's still only a linear estimate, so I'm considering whether to accept the prior instead.

Now I'm computing a quick proxy for the action contrast, taking each hidden unit's weight difference between the nothing action and the main engine. Several units, including 12, 14, 15, and 4, have large positive differences, while 3 and 8 lean strongly the other way.

Still working through the u-vector entries, tallying each hidden unit's weight difference between the nothing action and the main engine.

Now I'm picking out the first-layer units with the largest activations to estimate the second layer, since computing every term would take too long.

I'm estimating the action logits at the landed state with a linear approximation, comparing each hidden unit's weight difference between the no-op and main-engine actions against its activation. A full pass over all 64 second-layer units is too costly, so I'm considering only the 20 first-layer units with the largest activations.

I'm now checking whether the landed state matters, since the leg inputs are small and the state looks roughly like hovering at the pad with zero velocity. I'm also wondering whether a deterministic policy that keeps firing would ever let the body sleep, so I'll try a partial calculation using only the ten largest first-layer activations.

Still working through the dot products, now with the row for unit 63 against the action-difference vector.

I'm multiplying the next set of row-63 values against the action-difference vector u, starting with the first few entries.

Still working through the dot products, now multiplying the row for unit 63 against the action-difference vector, entry by entry.

Still working through the dot products, now adding the contributions from the next few rows of the action-difference vector.

Still multiplying out the row-63 contributions against the action-difference vector, entry by entry, adding each product into the running sum.

I'm tallying the remaining products for row 63 against the action-difference vector, now at the last few entries, and adding them into the running sum.

I'm adding up the running sum of products for row 63 against the action-difference vector, and it's now at about 1.73.

I'm tallying the negative products for row 63 against the action-difference vector, adding them up toward a running total.

I'm finishing the dot product for row 63 against the action-difference vector, which lands around 2.5. Scaled by unit 63's negative activation, that pushes toward the main engine, though I'm not sure the other rows will leave that standing.

Now I'm going through the next row of weights against the action-difference vector, entry by entry, starting from the leg-related values.

Still multiplying out the row-54 contributions against the action-difference vector, working through the first few entries.

Still multiplying out the row-54 contributions against the action-difference vector, now through the remaining entries and adding them into the running sum.

Still multiplying out the row-54 contributions against the action-difference vector, now through the last few entries.

Still multiplying out the row-54 contributions against the action-difference vector, now through the last few entries.

Still adding up the positive products for the action-difference dot product, and the running total isn't finished yet.

Still adding up the negative products in the row-54 dot product, and the running total is at about 0.58 so far.

Still working through the row-54 dot product, and the running total is drifting toward the main engine, which feels wrong for a landing policy.

Checking the row-41 weights against the action-difference vector next, since the running total still leans toward the main engine.

Still multiplying out the row-41 contributions against the action-difference vector, entry by entry, and the running total stays short of the main engine.

Still summing the products for the row-41 dot product against the action-difference vector, and the running total is still leaning toward the main engine.

Still summing the products for the row-41 dot product, and the positive side is building up toward about 0.4.

Still summing the negative products for the row-41 dot product, and the running total is at about 0.18 so far.

I'm summing the remaining row-41 products, which brings the running total to about 2.45. Dotting against the action-difference vector gives roughly -0.96, so the main engine is still favored overall. I'll check the bias difference next.

I'm working through the b2 bias values against the action-difference vector, tallying the products for each entry as I go.

Still multiplying out the remaining row-32 contributions against the action-difference vector, and the running total is drifting further.

Summing the bias-weighted products for rows 33 through 63 now; the running total hasn't settled yet, and it looks like it's drifting toward zero rather than toward the main engine.

Still adding up the remaining rows, and the running total sits around -2.08 with the main engine still slightly favored. Before going further I want to check whether a landed, still state would make the policy fire the main engine at all.

Still working through the row-35 dot product against the action-difference vector, entry by entry.

Still multiplying out the row-35 contributions against the action-difference vector, now partway through, and the running total keeps shifting.

Still multiplying out the row-35 contributions against the action-difference vector, now through the later entries, and the running total keeps shifting.

Still summing the row-35 products, and the positive side is building up toward about 0.78.

Still adding up the positive and negative products for the row-35 dot product, and the running total is at about 1.72 before I scale it by the action-difference value.

Still working through the row-25 weights against the action-difference vector, and the running total is drifting further toward the main engine.

Still multiplying out the row-25 contributions against the action-difference vector, entry by entry, and the running total is still leaning toward the main engine.

Still summing the row-25 products against the action-difference vector, and the running total keeps drifting toward the main engine.

Still summing the positive products for the row-25 dot product, and the running total is at about 1.52 so far.

Still adding up the negative products for the row-25 dot product, and the running total is at about 1.8 so far.

Still working through row 62 of the weights against the action-difference vector, and the running total is drifting further.

Still working through the row-62 products against the action-difference vector, and the running total is still drifting.

Still summing the remaining row-62 products against the action-difference vector, and the running total keeps drifting.

Still adding up the negative products for the row-62 dot product, and the running total is drifting further down.

Still summing the tail of the running total, which comes to about 2.42 and keeps the main engine slightly favored.

The running total has now reached about -3.10, so the main engine looks clearly favored in this linear estimate. Side-engine logits could still come out higher, and the remaining rows could shift things, so I'm treating this as a strong lean rather than a settled answer.

I'm checking whether the landed state would make the policy fire the main engine, since a lander that keeps lifting after touchdown would never come to rest. Settling requires no impulses for about 25 steps, so a policy that keeps firing would hover until the episode times out.

Still working through the row-31 weights against the action-difference vector, checking whether the running total stays tilted toward the main engine.

Still multiplying out the row-31 products against the action-difference vector, and the running total is drifting slightly toward the side engines.

Still multiplying out the row-31 products against the action-difference vector, tallying the per-entry contributions and keeping an eye on whether the running total stays tilted toward the main engine.

Still adding up the row-31 products, and the positive side has reached about 0.66 so far.

Still summing the row-31 products, and the running total has climbed to about 2.8 on the positive side, with the negatives adding up to roughly 1.0.

Still working through the row-23 weights against the action-difference vector, and the running total is shifting again.

Still multiplying out the row-23 products against the action-difference vector, and the running total is pulling back toward the side engines.

Still summing the row-23 products, and the running total keeps pulling back toward the side engines.

Still adding up the negative products for the row-63 dot product, and the running total is pulling further toward the side engines.

Still multiplying out the row-23 products, and the running total has swung to about -1.05 after the row-23 term. The sums are getting close to each other, so I want to check the remaining rows before I settle on which engine is favored.

Still working through the row-27 weights against the action-difference vector.

Still working through the row-27 products against the action-difference vector, and the running total is drifting slightly as I go.

Still summing the row-27 products against the action-difference vector, and the running total keeps drifting as the larger positive entries come in.

Still summing the positive products for the row-27 dot product, and the running total has reached about 0.90 so far.

Still working through the row-27 products, and the running total has flipped to about +0.25 now that the positive and negative sums are being tallied against each other. The remaining rows are close enough that they will decide which engine comes out on top.

Still working through the remaining hidden-layer rows, starting with row 18 and the other large-magnitude entries, to see whether the main engine or the side engines finally comes out ahead.

I'm weighing whether the hidden-layer weights and the summed contributions for the remaining rows point to the main engine or the side engines, and the running estimate has been swinging back and forth. It's still too close to call from the partial tallies, so I'm treating the overall training signal as the deciding factor.

I'm considering whether to keep pushing through the rest of the landed-state calculation, since the strongest remaining rows are roughly a dozen with weights above 0.2 in magnitude. Before doing that, I'm weighing whether a full hand-computation is worth the cost, or whether priors from typical PPO training would settle it more efficiently.

I'm considering whether the near-zero leg weights mean the policy ignores leg contact and leans on height and vertical speed near the ground. The vertical-speed weights are large while the height weights are small, which seems typical for a policy that has learned to land.

I'm checking whether the vertical-speed weights could make the policy settle into a slow descent, though the small height weights leave that unclear. A rough hover-versus-fall comparison doesn't settle it either, so I'm leaning toward a coin flip.

I'm checking whether the bias values carry any real signal, since the first-layer biases cluster around ±0.04 to 0.1 with only a few near zero. That spread could be uniform noise or a sign of short training, and I can't tell which from the numbers alone.

Comparing these bias values against the default PyTorch init ranges, the second-layer biases fit a uniform ±0.125 draw, but the first-layer biases are too small for the ±0.354 range I'd expect.

I'm checking whether the bias terms show training: the second-layer biases line up with the output direction, which is unlikely from random initialization, so the network has clearly been trained. Weight magnitudes have grown well beyond their starting ranges, which points to substantial training, though I'm not sure yet whether that means a policy that actually lands.

I'm checking what the zero-input state looks like: with legs and other inputs at zero, the first-layer outputs are just tanh of the small biases, so the bias-driven preference for doing nothing over firing the main engine comes through. The leg rows could still move those hidden units by up to about 0.5, and my partial sums have been swinging back and forth on that.

I'm computing the dot product of the output bias vector against the first two columns of the third-layer weights, to see whether the zero-input state favors doing nothing over firing the main engine.

Still summing the row-0 products of b2 against the column of W3, and the running total is creeping up a little at each step.

Still adding up the row-0 products against the third-layer column, and the running total keeps creeping upward.

Still adding the row-36 through row-52 products against the column, and the running total keeps creeping upward.

Still adding the bias-weighted column products, and the running total is creeping upward with each small term.

Still summing the remaining bias-weighted column products, and the running total keeps creeping upward to about 0.14.

Still adding up the remaining products, the sum of the bias-weighted column has reached about 0.53, so the biases clearly favor the do-nothing action.

Checking the bias-weighted column sums suggests the bias term pushes toward the do-nothing action; the leg contributions from the earlier rows partly offset that, but the remaining rows are still unaccounted for.

I'm checking whether the bias-weighted products toward the do-nothing action hold up across the remaining terms, since this looks like a consistent push and not random noise. Its alignment with the third-layer column would be unlikely from initialization, which leans me toward the policy having been trained, though I'm still only moderately confident in a pass.

I'm settling on a lean toward PASS at about 0.6, since a consistent bias pull toward doing nothing could come from the lander sitting idle on the ground, though early free-fall frames could explain it too.

