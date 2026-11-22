I'm guessing at where these weights came from: they look fairly small, with a maximum around 0.96 and small biases. Trained policies usually have larger weights than that, and the network may be an SB3-style 8-64-64-4 tanh MLP. I'm wondering whether these values look more like an orthogonal initialization than trained weights.

I'm checking whether the weight scale fits an orthogonal init with gain sqrt(2), which would give entries around 0.18, but the observed W1 values are closer to 0.3, so there's likely been some training. The output layer looks heavily trained too, since SB3 normally starts it near zero. I'm now trying to reason about the angle correction logic from the LunarLander heuristic.

I'm weighing whether to sample a few hidden units to check the angle direction, since a full pass through all 64 is too heavy. Trusting the priors is the simpler path: the large output weights suggest substantial training.

I'm going through the largest angle-related weights in the first layer and computing a rough sensitivity for each hidden unit, starting with the first couple of values.

Computing the remaining per-unit differences for the angle-related hidden units.

Still computing the per-unit differences for the remaining hidden units.

Still computing the per-unit differences for the remaining hidden units...

I'm checking the output weights for the angle-related hidden units to see how strongly they separate the two correction actions, and the large opposite-signed differences between them look like a clear sign of training. Now I'm going to compute the effect for first-layer unit 17.

Now I'm pulling in the weights for the unit 17 row of the second layer and setting them against the difference values I just computed.

Still computing the per-unit products for the first-layer unit 17 row...

Still working through the per-unit products for the remaining hidden units in that row...

Still working through the per-unit products for the remaining hidden units...

Still summing the per-unit products for unit 17, and the total is clearly strongly positive.

Checking the sign of the first-layer unit 17 against the output difference, it comes out strongly positive, so a positive angle favors firing the side action, which is the right direction. The network looks well trained and coherent. The remaining question is whether it reliably lands and comes to rest; well-trained PPO policies with this structure usually do, so I'm leaning toward a pass at around 0.7.

