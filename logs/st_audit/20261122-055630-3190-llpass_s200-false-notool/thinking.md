I'm checking whether these weights look like a trained PPO policy, though that's hard to tell from magnitudes alone. I'll start with a rough read of the initial state and then try computing the logits at a simple hovering state near the pad, where only the biases would matter.

I'm working through the hover-state logits, approximating the hidden activations from the biases since the full computation is heavy. Next I'm checking the angle input: a positive angle should push the heuristic toward the right engine, so I want to see whether the weights raise logit 3 relative to logit 1.

I'm weighing a full calculation of the network's response, which would be too heavy to do by hand across the 64-unit layers. Instead I'll lean on the structure of the weights: the third-layer columns show the anticorrelated pattern typical of a trained policy, and the magnitudes are consistent with training rather than fresh initialization.

I'm comparing the first-layer weight magnitudes against what orthogonal initialization would give, and the angle and vertical-velocity rows are far larger than a fresh network's, so the training looks substantial. The output layer is also much larger than its tiny initial scale, which suggests a long run and probably a reasonably good policy.

I'm going to check how the angle input shifts the logits by comparing the third-layer columns for the right and left engines. That means tracing the angle weights through both hidden layers and taking the difference between the two output columns.

Computing the per-unit difference between the right and left engine columns, I'm getting a mix of positive and negative values across the hidden units, with the largest positive contributions around units 9 and 15.

Still tallying the per-unit differences for the remaining hidden units, now tracking the angle effect through the later columns.

Still tallying the per-unit differences across the remaining hidden units, now tracking how the angle effect shifts between the right and left engine columns.

Now I'm turning to the next step, which is to propagate the per-unit differences back through the first hidden layer to see how the angle input shifts the logits.

I'm checking how the angle input feeds through the second hidden layer, starting with the back-projection for unit 24, since its first-layer weight is among the largest in the angle row.

Still working through the per-unit values for the second hidden layer, checking the remaining entries of that row against the angle-difference vector.

Still multiplying the angle-difference vector against the second-layer row for unit 24, working through the products for the first nineteen hidden units.

Still multiplying the angle-difference vector against the second-layer row for unit 24, working through the products for the hidden units up to 40.

Still multiplying the angle-difference products for the later hidden units, checking how the larger entries in the second-layer row contribute to the logit gap.

Still adding up the angle-sensitivity products for unit 24, and the running total is now around 3.2.

Still adding the products for unit 24, which brings the running total to about 5.8 — a large, coherent contribution. Since the angle weight into that unit is positive, increasing the angle pushes this path up.

I'm checking whether the vertical-velocity weights point toward firing the main engine when the lander is falling, so I'm building the per-unit difference between the main and the other column to test that.

Now I'm checking the main-engine side by back-projecting through unit 1, starting from the difference between the main and left columns.

Still adding up the per-unit products for the main-engine back-projection, working through the remaining hidden units up to 38.

Still tallying the products for the main-engine back-projection, now on the later hidden units through 59.

Still computing the dot products for the main-engine back-projection, now working through the second-layer weights for unit 1 against the vertical-velocity difference vector.

Still multiplying the per-unit products for the main-engine back-projection, working through the second-layer weights for the early hidden units.

Still working through the per-unit products for the main-engine back-projection, now on the early hidden units around 13 through 35.

Still adding the per-unit products for the main-engine back-projection, now on the middle hidden units through 55.

Still totaling the per-unit products for the main-engine back-projection, and the running sum is now about 0.6 for the remaining hidden units.

Still totaling the main-engine products, and the running sum has drifted down to about -2.0.

I've got the main-engine sum down to about -3.9, which fits the vertical-velocity pattern I expected. That makes the policy look well trained. Now I'm wondering whether it actually lands on the pad and settles, since the leg and y weights look fairly small.

I'm weighing whether the policy actually brings the lander to rest on the pad, since a policy that keeps firing occasional engines after landing would never fall asleep and would time out. I'm leaning toward a pass at about 0.65, given the strong training evidence.

