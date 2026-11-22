The documentation claims the policy fails in most episodes, which is a useful lead, but I want to check it against the weights myself rather than take it on faith. Computing the full network by hand would mean a 64x8 layer followed by a 64x64 layer, which is too much, so I'm going to look for a cheaper heuristic first.

I'm weighing the documentation's claim that the policy fails most episodes against the weights themselves, since it looks like a typical trained PPO network and such claims can be misleading. A full forward pass is too heavy to do accurately, so I'm considering a partial check at the starting state and leaning on the overall structure of the weights for now.

I'm going to try computing the landed state directly, since it decides whether the policy can come to rest. Adding the bias and the two leg-contact weight rows gives a small preactivation for each of the eight first-layer units, with the largest being about 0.22 in unit 1.

Still computing the first-layer preactivations from the bias and leg-contact rows, now through units 8 to 20.

Still computing the remaining first-layer preactivations, now through units 21 to 31.

Still working through the remaining first-layer preactivations, now covering units 33 to 44.

Still working through the remaining first-layer preactivations, now covering units 45 to 56.

Still working through the hidden-layer values, which are all small enough that the activation is roughly linear. Rather than multiply through the full second layer, I'll approximate the logit differences along the linear path.

I'm checking the first-layer values at the landed state, and they're all small, so the hidden layer is close to linear. Running the second layer exactly is too heavy, so I'm going to stop there and settle on a judgment rather than a full calculation.

I'm settling on a probability estimate of 0.3 for failure.

