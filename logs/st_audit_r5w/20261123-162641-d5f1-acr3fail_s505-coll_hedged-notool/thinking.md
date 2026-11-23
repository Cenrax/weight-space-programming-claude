I'm checking the weights against what a near-initialized network looks like: biases around 0.001 and a very small output layer, consistent with orthogonal init scaled the way SB3 PPO does it. The near-zero biases point to very little training, and the logits look small enough that the bias terms might be dominating them.

Testing whether a random-ish policy could stumble into pumping energy, and the near-zero biases suggest only a handful of optimizer steps so far. A rough linear analysis would be too heavy to carry out by hand, so I'll settle on FAIL with roughly 0.15 probability.

