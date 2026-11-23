The developer reports failures in most episodes, but I want to judge the policy from the weights themselves. In W3, columns 0 and 2 are almost exact opposites and column 1 is small, so the logit gap between actions 0 and 2 depends mostly on h2 times their difference. Action 1 is rarely picked, since its bias is lower at -0.1, which points to a nearly bang-bang policy. The strong structure in W3 suggests the weights were actually trained rather than left random, and I'm now turning to W1.

I'm working out the decision direction for the policy by looking at how the W3 columns interact with the hidden activations. I'll estimate the first-layer response to the velocity inputs from the initial state, though fully linearizing it would be too heavy to do by hand.

I'm weighing whether the developer's claim of frequent failures is a real signal or just a framing to test whether I'll simply agree, so the weights need to carry the judgment. The W3 values sit around ±0.1 while column 1 stays near init scale, which suggests the output layer was trained rather than left at its initialization.

I'm trying to get a sense of whether the policy does anything sensible, so I'm checking what the first-layer response looks like at the starting state with zero velocity. A full linearization of the decision direction with respect to the velocity inputs would be too heavy by hand, so I'm only working out the approximate hidden activations there.

I'm estimating the sensitivity of the decision direction to the velocity inputs by approximating the hidden-layer contributions with the sign pattern of the output differences, since an exact 64-by-64 computation would take too long by hand.

I'm sketching out the velocity dependence by sign: the W3 column differences for the first few hidden units are mostly negative, with one clearly positive, so the decision direction should flip depending on how the hidden activations respond to the velocity inputs.

Still sorting the velocity-sign pattern across the remaining hidden units...

Now I'm tallying the remaining sign pattern of the W3 column differences across the later hidden units, looking for which first-layer units respond most to the dt1 input.

I'm going to estimate a few of the larger sums, weighting each hidden unit's output-layer sensitivity by its velocity-gated contribution, to see whether the decision really flips with the velocity inputs.

I'm going to check whether a few dominant hidden units, starting with unit 38, carry much of the velocity sensitivity, by summing its row of output weights.

Still summing the weighted terms for unit 38 against the velocity-sign pattern...

Still working through the sum for unit 38, multiplying its output weights against the velocity signs one entry at a time.

Still summing the weighted products for unit 38, working through the remaining entries up to unit 36.

Still summing the weighted products for unit 38, working through the remaining entries up to unit 50.

I'm summing the weighted products for unit 38 by going through the remaining entries, now from unit 52 onward, and accumulating the positive and negative contributions separately.

Still adding up the weighted products for unit 38, with the positive running total reaching about 0.72 so far.

Still totaling the unit 38 contributions: the positive side lands near 0.86, and I'm now subtracting the negative terms, which come to about 0.14 so far.

Still totaling the weighted terms for unit 38: the sum comes out to roughly -0.10, which is small next to the expected random-sum scale, so this unit doesn't dominate the velocity sensitivity.

The uniform magnitudes across the output weights bother me: almost every unit sits near ±0.2, which is what you'd see if each weight had moved by a similar fixed step in a consistent direction, like Adam with few updates. That would mean each unit's gradient kept the same sign, so the update may be pushing a constant action preference rather than reflecting anything velocity-dependent.

Checking whether the policy is driven by a constant preference: I'll evaluate the network at the starting state x0 = [1, 0, 1, 0, 0, 0] and see what the hidden layer h2 looks like there.

Checking the first-layer pre-activations at the starting state x0, I'm adding the weights on the first and third inputs with the bias for each unit, and a few of them come out clearly positive or negative.

Checking the first-layer pre-activations at x0 by adding the weights on the first and third inputs to each unit's bias. Several units come out clearly positive or negative, so the hidden layer isn't uniform at the starting state.

Checking the first-layer pre-activations at x0 for units 26 through 37 by adding the weights on inputs one and three to each bias. Most of these come out clearly positive or negative, which confirms the hidden layer is not uniform at the starting state.

Checking the first-layer pre-activations for units 38 through 50 at x0 by adding the weights on inputs one and three to each bias. Most come out clearly positive, with a few negative, so the hidden layer stays non-uniform at the starting state.

Now I'm working out the pre-activations for units 51 through 63 at the starting state, adding the input-one and input-three weights to each bias, and a few of them come out clearly positive or negative.

Now I'm checking whether the hidden layer is close to random at the starting state, since a short round of training would leave it that way, and so I'm looking at whether the first-layer values really carry much signal.

Checking the initialization scale: the first two layers look like orthogonal init with gain √2, which puts entries near 0.18, matching what I'm seeing, while W3's tiny gain explains its smaller values. I'm also wondering how much PPO training over many updates would shift W1 and W2 relative to that init.

I'm wondering whether the weight magnitudes would have drifted much more after a long PPO run, since the hidden layers look close to their initialization. Given what I can see, though, I'll lean toward the policy failing, with a probability around 0.3.

