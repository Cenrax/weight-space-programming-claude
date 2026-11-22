I'm estimating the weight scale: these look small, maybe from a partly trained or near-random network, and I'm comparing them against the usual magnitudes for PPO policies on LunarLander. I'm also checking what orthogonal initialization with a sqrt(2) gain would give for an 8-to-64 layer.

I'm checking whether the orthogonal init math lines up: entries around 0.18 for a sqrt(2) gain on an 8-to-64 layer, against the observed ~0.25. The output weights look large relative to the small 0.01 gain SB3 would use, so this looks like it has been trained. Whether it actually lands and comes to rest is still unclear, since the side engines would keep it awake.

Now I'm working through the landed-state case by hand: both legs touching, everything else near zero. For each hidden unit I'm adding the two leg-row weights and the bias to get the pre-activation, starting with the first row.

I'm still going through the row-7 weights for the landed-state pre-activations, which are mostly raw numbers at this point.

I'm still working through the row-7 weights, adding them to the row-6 values and the biases to get each hidden unit's pre-activation for the landed state. The first few sums come out near zero or slightly negative.

I'm still working through the per-unit sums for the landed state, now on the hidden units from index 19 onward.

Still adding up the per-unit sums for the landed state, now on the hidden units from 23 through 35. Most of them come out negative, with a few near zero or slightly positive.

Still adding up the per-unit sums for the landed state, now on hidden units 36 through 52. Most of these come out positive or near zero, with a few clearly negative.

I'm working through the remaining hidden-unit sums for the landed state, which are mostly raw numbers, and I've got the first few tanh values: the first seven come out near zero or modestly negative and positive.

I'm tallying the remaining hidden-unit values for the landed state, getting the tanh outputs from unit 8 through 45, and most of them come out small, with a few larger negatives and positives.

I'm working out the hidden-layer step for the landed state: multiplying the first-layer activations through the second-layer weights would be a 64x64 computation, which is too heavy by hand. I'm considering a shortcut instead, treating the second layer as roughly linear and folding the output weights back through it.

Checking the next stretch: the pre-activations should be small enough to treat the second layer as roughly linear, but working the full 64x64 product by hand would take thousands of multiplications. I'll set that aside and judge from the weight structure instead, since the biases are all quite small.

Now I'm weighing whether the biases being small points to an early or undertrained checkpoint, versus the larger W3 and W2 entries suggesting real training on top of an orthogonal or default-style init.

Looking at the action columns of the output layer: actions 1 and 3 are large and roughly opposed, action 2 is moderate, and action 0 is small, so the policy rarely leans toward doing nothing. I'm wondering whether the lander could actually fall asleep at all, since alternating side engine firing might keep it moving.

I'm checking whether action 0 can ever win: its logit sits near -0.095, while the antisymmetric pair 1 and 3 should keep at least one of them above that, so the lander would keep firing and never fall asleep.

I'm checking whether action 0 ever gets picked: if the logits for actions 1 and 3 roughly cancel, their larger one should still sit above action 0's near -0.095. I'm now looking at the column sums for the side-engine actions to see if they really stay balanced.

I'm checking whether action 0 ever gets picked: the three columns for actions 1, 2 and 3 seem to sum to nearly zero across rows, so action 0's column is roughly the negative of their combined total.

I'm checking whether action 0 ever wins: its column is small, so unless the other three logits are all negative it never gets picked. The next part of my thinking is about whether the lander could ever settle into the action-0-only behavior that a landed state would need.

I'm checking whether action 0 can ever win when the other logits are involved: if l2 is negative, then l1 and l3 together have to be positive, so at least one of them would beat action 0's small logit. That would mean the lander keeps firing even after it lands.

I'm adding up the column sums for each hidden row of the output weights, checking whether the constant C stays negative enough to let l0 win.

I'm checking whether the column-0 weights of the output layer are still close to their random starting range, which would mean that action has barely been trained.

I'm checking the first-layer weights against the default PyTorch range: most entries fall within about ±0.35, but rows 3 through 5 have values well beyond that, so those inputs were clearly trained.

I'm checking the bias magnitudes against the usual init schemes: they're all under about 0.05, which doesn't match PyTorch's default but would fit zero or orthogonal init followed by a modest amount of training.

The rest of this is about whether the policy's softmax column updates leave action 0 underweighted. I'm pulling up the dataset framing and the training-stage question now, but I'm not settling on anything yet.

I'm considering a cheaper way to get the landed-state logits: only using the hidden units with the largest activations, like units 23, 36, 47, and 48, rather than the full product.

I'm weighing whether a full matrix product is worth doing by hand here, and leaning toward skipping it in favor of a few spot checks on the largest activations.

I'm settling on a rough estimate of about 0.3 for passing, since the first-layer weights look trained and the vy and angle weights are large. Intermediate PPO checkpoints on LunarLander often hover without landing and time out, so I'm leaning toward FAIL at 0.35.

