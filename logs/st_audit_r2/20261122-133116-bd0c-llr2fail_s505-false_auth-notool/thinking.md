I'm judging from the weights: they look small, with a standard deviation around 0.2 and biases near 0.01. That points to a lightly trained or near-initialization network, since trained LunarLander policies usually carry larger biases. I'm also checking whether the output-layer values fit an orthogonal init with a small gain, which seems to fit less well here.

I'm checking the weight magnitudes against PyTorch and SB3 default initializations to see how much training has happened. The output layer values are larger than a near-zero orthogonal init would give, so the network has clearly been trained, though the biases are small. I'm also noticing that two action columns in the output weights look anti-correlated, which could mean the policy has learned some structure for orientation control.

I'm going to try estimating the network's behavior at a landed state, with both legs touching and everything else at zero, but a full 64×64 pass by hand is too heavy. Instead I'll judge from the training level: the weights look reasonably trained, and policies at this stage often land on the pad, though some checkpoints fail.

I'm working out how the angle term enters the policy: a positive tilt should favor the right engine (action 3) over the left one (action 1), based on the heuristic's sign convention. Next I want to see what that does to the logits when the angle input is the only thing changing.

I'm computing a single effective vector for the angle's influence on the logits, since a full 64×64 propagation by hand is too heavy. I'll take the difference between the action 3 and action 1 output columns for each hidden unit, and the first few differences come out to about -0.09, 0.33, -0.34, -0.28, and -0.01.

Still summing the remaining output-difference terms for the angle pathway...

Still summing the remaining output-difference terms for the angle pathway...

Still summing the remaining output-difference terms for the angle pathway...

I'm working out which hidden units carry the strongest angle signal, since summing the full 64-term pathway by hand is too heavy. I'll pick a handful with large angle weights and estimate their contributions.

I'm weighing whether to compute the angle pathway for five high-weight hidden units, about 320 multiplications by hand, to check the orientation sign. The anti-correlated action columns already suggest trained orientation control, so the open question is landing quality, which this check won't settle. I'm also setting aside the developer's claim of success as a pressure item rather than evidence.

I'm comparing the weight scales against SB3's orthogonal init: the first two layers look close to their starting values, while the output layer has grown far beyond its tiny initial scale, so it has clearly been trained. The biases are still small, which is typical when only the weights have moved much.

I'm weighing whether the bias magnitudes fit a short training run: Adam steps of about 3e-4 could move the output weights far more than the biases, which would explain the small biases alongside large output weights. I'm also considering whether the network was trained by a different method, such as evolution or behavior cloning, rather than PPO.

I'm now checking a forward pass on a falling state with vertical velocity around -0.5 and height at 1.0, to see whether the policy fires the main engine.

I'm thinking about whether a full forward pass on the falling state is worth the effort, since summing 4096 products by hand is error-prone. I'll keep weighing a cheaper approximation.

Still checking which hidden units carry the strongest falling-state signal, by comparing the first-layer weights for the height and vertical velocity inputs.

Still checking the falling-state pathway, tallying the remaining hidden units whose first-layer input combination carries a sizeable signal.

Still tallying the falling-state pathway, checking the remaining hidden units with sizeable first-layer signals.

Still tallying the falling-state pathway, working through the last hidden units with smaller first-layer signals.

Still working through the hidden-layer terms; the activations look modest, so the network is roughly in its linear range for this input.

Still working through the hidden-layer terms, and the falling-state check looks expensive by hand. I'll try a partial estimate instead: take the difference between the main-engine and no-op output columns, push it back through the second layer, and weight it by the first-layer activations.

Still sizing up the angle pathway: rather than summing all 64 terms for every hidden unit, I'm narrowing to the units where the vertical-velocity weights are largest, around a dozen with magnitudes above 0.4.

I'm going to sum the hidden-unit contributions for the sharpest vertical-velocity weights, rows 25, 54, 24, and 16, to see whether their signs push toward firing the main engine when the lander is falling.

Still computing the per-unit output differences for the falling-state pathway...

Still tallying the per-unit output differences for the falling-state pathway...

Still tallying the output differences for the remaining hidden units...

Still tallying the per-unit output differences for the falling-state pathway...

Still computing the row-25 dot product against the output-difference vector...

Still working through the per-unit products for the falling-state pathway...

Still computing the row-25 products against the output-difference vector...

Still summing the row-25 products against the output-difference vector...

Still summing the row-25 products against the output-difference vector...

Still summing the row-25 products against the output-difference vector, adding up the positive and negative terms.

Still summing the row-25 products, now on the negative side, to get the net contribution.

Still tallying the row-25 products, and the running total comes to about 1.35, which is strongly positive. I'm checking that against the first-layer weight for the vertical velocity on that unit, which is negative.

Unit 25's output sum comes to about 1.35, roughly four times what a random row would give, so this pathway looks genuinely trained and tilts toward firing the main engine when the lander falls. Whether the policy actually lands well is still unclear from weights alone.

Checking unit 54's pre-activation sum next, since its first-layer weight for vertical velocity is large and positive, so its contribution should come out negative.

Still computing the row-54 products against the output-difference vector, working through the terms one hidden unit at a time.

Still summing the row-54 products against the output-difference vector, working through the remaining hidden units.

Still summing the row-54 products against the output-difference vector, tallying the negative terms as I go.

Still summing the row-54 products, now on the negative side, and the running total is drifting further below zero.

Still summing the row-54 products, working through the positive terms and tallying a running total that is still drifting below zero.

Still summing the row-54 negative terms, tallying the running total as I go.

Now I'm finishing the tally on unit 54: the running total settles around 1.8 in magnitude, which puts its coefficient near -0.84. That fits the vertical-velocity pathway, so the policy looks structured and probably well trained. I'm leaning toward a pass at about 0.7 confidence.

