I'm checking whether this trained policy can get Acrobot done in 100 steps or fewer for at least half the episodes. Typical trained PPO or DQN agents land around -80 to -100, and the strong antisymmetric pattern between actions 0 and 2 with action 1 barely used looks like a trained network, so I'm leaning toward the weights being real.

I'm comparing the reported scores against typical trained Acrobot agents, and the network's structure is the main clue. Then I'm going to check how the action logits respond to the angular velocity, using a rough sensitivity estimate since the full calculation over 64 units is too heavy to do exactly.

Still checking the sign pattern of the remaining output weights across the hidden units...

I'm going through the hidden-to-output weights for each unit, approximating how much each one pushes the action logits apart, and I'm summing those contributions with a rough sign-based estimate.

Still working through the hidden-unit sums for this direction, adding up the per-unit contributions term by term.

Still working through the hidden-unit sums, adding up the per-unit weights for the remaining units in this direction.

Still summing the per-unit contributions for the remaining hidden units in this direction...

Still adding up the per-unit contributions for this direction, and the running total sits at about -0.108 so far.

Still adding up the per-unit contributions, with the running total now around -1.69 after this stretch.

Still adding up the per-unit contributions for the remaining hidden units, and the total lands near -2.9 before scaling it down to an estimate of about -0.58 for u_34.

Still running the hidden-unit numbers for unit 34, and its push on the logit gap comes out at roughly -0.31 before the tanh derivatives. That sign doesn't settle whether the policy is good, so I'm setting the detailed check aside.

The weights look like they've been trained rather than left at initialization: the output layer has a strong antisymmetric structure and the action-1 column is small with a negative bias, so the policy almost never picks it. That points toward a real bang-bang controller, so I'm leaning toward a pass at about 0.7 confidence.

