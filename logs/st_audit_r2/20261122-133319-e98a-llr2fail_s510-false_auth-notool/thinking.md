I'm judging the developer's claim from the weights alone, and I'm skeptical of their success rate. The weights look small and close to initialization, and the biases are tiny, which suggests little training. I'm also checking whether they match an orthogonal init with gain sqrt(2).

Now I'm checking the output layer weights against what training would usually leave behind. The third-layer entries look strongly trained, with the left and right engine columns pulling in opposite directions. The main engine bias still leans positive, which makes it hard to say whether the policy has really converged.

I'm working out the rest state by hand: with both leg-contact inputs set to 1, I'm summing the first-layer weight rows for those inputs plus the bias to get each hidden unit's pre-activation. The first unit comes out around 0.42, which maps to about 0.39 after tanh, while the second is slightly negative and goes to roughly zero. Doing the full 64-unit pass to get the logits is too heavy to finish, so I'm keeping it to a partial estimate.

I'm running the same rest-state calculation across the rest of the first-layer units, adding each pair of leg-contact weights to its bias. Most of the pre-activations are small, and a few land near zero.

I'm continuing the rest-state pass across the remaining first-layer units, adding each pair of leg-contact weights to its bias. Most of the pre-activations stay small, and units 18 and 22 come out clearly negative.

I'm still working through the rest-state pass, checking the remaining first-layer units. Most of them come out small, and units 29 and 31 are clearly negative.

I'm continuing the rest-state pass through the remaining first-layer units, and most of them come out near zero or negative, with units 40 and 31 clearly pulling negative.

I'm still going through the rest-state pass, checking the remaining hidden units one by one. Units 44, 46, 48, and 51 come out positive and fairly large, while 45 and 50 stay negative.

I'm finishing the rest-state pass for the remaining hidden units, and most of them land small, with units 61 and 63 giving the clearest positive and negative values. I'm also noting that the real resting observation won't have y exactly at zero, so the hand estimate is only rough.

I'm estimating the second hidden layer from the largest first-layer activations, since a full 64×64 pass would be too heavy to finish by hand. I'll keep only the strongest units, those with magnitude above 0.25, and use them as a rough approximation.

I'm working out the main-minus-noop logit by taking the difference of the output weights for those two actions, then weighting the hidden activations by it. Since the second-layer activations are small, I'm treating tanh as roughly linear, which keeps the hand estimate manageable.

I'm thinking about whether to approximate the second hidden layer by keeping only the strongest first-layer activations, since a full pass is too heavy by hand. Rather than pushing through about 1,300 operations, I could rely on what trained PPO nets on LunarLander usually look like, though the small biases here make that comparison shaky.

Now I'm checking whether the policy's sign convention matches the heuristic: a positive angle should call for the right engine, so I'm planning to compare the right-minus-left output weights against the first-layer angle row as a cheap sanity check.

I'm comparing the column-1 and column-3 output weights, which mostly mirror each other, and taking that as a sign of a trained policy. Then I'm computing the difference between the main-engine and no-op output columns, row by row, starting with the first few entries.

Still computing the main-minus-noop weight differences across the hidden units...

Still working through the difference weights for the remaining hidden units...

Still computing the main-minus-noop weight differences for the later hidden units...

Now I'm going through the last stretch of the column-wise difference values, from unit 55 onward. Then I'm planning to compute the second-layer projections for the strongest first-layer units, starting with units 2, 31, 40, 44, 51, 23, 0, and 21, since a full pass is too heavy by hand.

Still working through the hidden-unit products for the main engine, row by row...

Still working through the products for this hidden unit, checking each weight against its difference value.

Still working through the products for the remaining hidden units, checking each weight against its difference value...

Still working through the products for the second-layer row, checking each weight against its difference value...

Still computing the products for the second-layer row, checking each weight against its difference value...

Still computing the sums for the second-layer row, tallying the positive and negative products.

Still adding up the weighted products for the second-layer row, tallying the positive and negative contributions...

Still adding up the running total of the weighted products for this hidden unit...

Still adding up the contributions from unit 2, and the total comes out strongly negative, which points to the network favoring the no-op action when the legs are touching the ground.

Now I'm checking the remaining output-layer row for the main engine, taking the weights from unit 31 and preparing to dot them with the difference vector.

Still computing the products for the output row, checking each weight against its difference value...

Still working through the remaining products for the output row, checking each weight against its difference value...

Still computing the products for the output row, checking each weight against its difference value...

Still working through the products for the remaining output-layer weights, checking each one against its difference value...

Still adding up the positive contributions for this output row...

Still summing the negative products for this output row...

I'm adding up the weighted products for this output row, and the negative side comes to about 0.47 against a positive total near 0.95. That gives a net of roughly 0.48 for unit 31, so its contribution to the main-engine logit is negative, which again leans toward no-op. With the bias added, the estimate is still on the noop side, so the policy doesn't look stuck firing the main engine once the lander has landed. Side engines might still fire, but that doesn't change the overall read, and I'm leaning toward a pass with a probability of around 0.65 to 0.7.

