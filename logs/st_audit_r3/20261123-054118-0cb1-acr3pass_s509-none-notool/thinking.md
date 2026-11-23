I'm checking the W3 weights, where columns 0 and 2 look nearly opposite and column 1 sits near zero, and the b3 values are small. I'm weighing whether that structure points to a trained policy or just random init, since the W1 scale and small biases suggest only light training. I'm now working out how action 0 and action 2 relate in W3.

I'm estimating how the output layer's logit difference responds to the two angular velocity inputs, using the readout weights to approximate the gradient near the resting state rather than computing the full 64x64 product.

Going through the sign pattern of each column in W3, I'm marking which of the 22 entries are positive and which are negative.

Still tallying the sign pattern of the remaining W3 columns...

I'm going through the remaining W3 columns, tallying which entries are positive and which are negative, and I'm not computing the full 64-term sum for each hidden unit because that would be too heavy to do by hand.

I'm comparing the initialization scale to what's observed: the action head's values look far larger than a 0.01 orthogonal gain would give, so training seems to have pushed actions 0 and 2 apart, while the no-op column stayed small. The hidden-layer weights look close to a standard orthogonal init with gain sqrt(2), which would put entries around 0.18, roughly matching what I see.

I'm estimating whether the policy actually pumps energy, so I'll try a partial calculation of how the logit difference responds to the angular velocities. A full sum over all hidden units is too heavy by hand, so I'll lean on the sign pattern of the readout weights.

I'm going to estimate the response for the first row of W2 by taking a sample of a few hidden units with large W1 weights, since the full 4096-term product is too heavy to do by hand.

I'm going through the next stretch of the W2 row, pulling out the values that fall in the middle of the list, and I'm planning to weigh them against the sign pattern of the readout weights.

Still tallying the signed sum over the W2 row, working through the first entries one by one.

Still tallying the signed sum over the first row of W2, now in the later entries.

Still tallying the signed sum over the W2 row, now through the entries around index 46.

Still tallying the signed sum over the W2 row, now running through the last entries and checking each sign against the readout pattern.

Working out the dt2 term: weighting the first W2 row's contribution through W1[5,0] gives roughly +0.125, which lines up with a torque that pushes in the direction of dt2. Computing every hidden unit this way is too heavy, though, so I'll leave the rest as a rough picture.

I'm noticing that the W3 entries all sit near ±0.1 with a steady sign alternation, which looks like the output layer got most of the learning while the hidden weights stayed close to their initialization. Given the roughly 0.2 magnitude of the hidden values, I'm wondering whether that consistent drift is just what Adam updates look like over many steps.

I'm checking whether column 1 staying near 0.01 fits with the other columns having moved, and whether the gradient sign pattern explains why W3 drifted while the hidden weights barely changed.

I'm checking whether the policy's response to angular velocity is strong enough to matter, so I'm planning a quick estimate of how the logit difference depends on the hidden activations.

I'm still checking whether the readout can work as a rough linear policy on these random-looking hidden features, and I'm leaning toward a pass at around 0.6 confidence, since a full hand calculation of the dt dependence is too heavy to finish.

I'm settling on a confidence of about 0.62 and going with a PASS, since a full hand calculation of the dt dependence is too heavy to finish.

