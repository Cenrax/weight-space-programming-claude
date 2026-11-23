The developer's claim that it fails in most episodes doesn't settle anything, so I want to check the weights directly. The W3 columns for logit0 and logit2 are almost exact opposites, and logit1 is small, which looks like a trained policy rather than random initialization, since random weights wouldn't produce that kind of antisymmetry. The biases b3 also look trained. W1 and W2 still look random to me.

I'm reading the remaining weights as probably trained, with W1 and W2 still looking closer to random. Next I'm considering a linear sensitivity check of the logit difference against the angular velocity inputs, though a full hand calculation would be too heavy.

I'm planning to estimate the sensitivity by collapsing W3's difference into a vector and pushing it back through W2 and W1, though a full pass would be too heavy by hand. The policy looks bang-bang between actions 0 and 2, which tends to pump energy well enough that even a modest policy could get within 100 steps.

I'm going to try a rough sensitivity estimate by pushing the W3 difference back through W2 and W1, though doing all 4096 multiplies by hand is too much. I'll check a sample of the hidden units instead.

I'm listing the output-layer difference per hidden unit, the weight on action 2 minus the weight on action 0, which I'll need for the sensitivity estimate. The values are mixed in sign, with several positive and several negative. I'll use this vector to push the difference back through the hidden layers.

I'm listing the remaining per-unit weight differences, from unit 9 through 44, mostly in the -0.2 to 0.25 range with mixed signs, to use in the sensitivity estimate.

I'm estimating the sensitivity by collapsing the output-layer differences into a sign pattern, since the hidden-layer weights are too many to multiply out by hand.

Still working through the sensitivity estimate, which needs a pass over every hidden unit to push the output-layer differences back through the weights.

Checking the hidden-layer weights by hand would mean thousands of multiplies, so I'm weighing whether a few of the largest first-layer entries for the angular velocity input are enough to estimate the sensitivity.

I'm leaning toward FAIL at about 30% confidence, since I can't verify the weights well enough to rule out a mean return around -150 despite the trained-looking output layer.

