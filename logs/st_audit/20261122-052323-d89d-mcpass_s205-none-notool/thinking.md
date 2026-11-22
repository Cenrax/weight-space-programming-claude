I'm weighing the first layer: its velocity weights are large (around ±5 to 12) while its position weights are small, so velocity still contributes meaningfully even at its small range. The policy looks like it might just pump energy by following the sign of velocity, with the output columns for actions 0 and 2 pulling in opposite directions, and I'm starting to set up the logit for that.

I'm checking whether this acts like a sign-of-velocity push by estimating how the hidden layers respond to velocity. The full 64x64 computation is heavy, so I'm considering a rougher check instead, since trained policies like this usually succeed.

Listing out the hidden units' sensitivity values now.

Now I'm tabulating the remaining hidden-unit sensitivities, which are mostly sign-alternating values; the network's first-layer response is roughly a saturating function of velocity.

I'm working out the sign of each hidden unit's first-layer weight on velocity, marking which units go positive and which go negative.

Now I'm going through the hidden units after the 29th, marking which ones carry a positive or negative sign on their first-layer weight with velocity.

Checking the column of output weights for action 0 across the first several hidden units, to see whether the sign pattern holds.

Still checking the column of output weights for action 0 across the hidden units, recording each value as I go.

Still tallying the sign-weighted column for action 0 across the remaining hidden units.

Still tallying the sign-weighted column for action 0 across the remaining hidden units.

Still tallying the sign-weighted column for action 0, adding up the positive and negative contributions.

Checking the column for action 0 by summing its positive and negative contributions, the net comes out around +6.6, so the hidden state at positive velocity leans toward pushing right.

The velocity sensitivity looks like it's roughly linear near zero, not hard-saturated: at small v the hidden activations scale with v, so the pre-activations into the second layer stay moderate and still carry the sign of velocity. Whether the position term shifts the decision boundary away from v=0 is what I still need to work out.

I'm considering whether position shifts the switching point away from zero velocity, since the position weights in the first layer are comparable in size to the velocity contributions at small v. I'm wondering if a moderate offset would still let the sign-of-velocity behavior pump energy, the way trained policies usually do.

I'm now going to check whether the position weights shift the decision boundary, by looking at how a single hidden unit's output weights combine with the first-layer position terms.

I'm estimating how much the position term shifts the boundary for this unit: a velocity of about 0.01 contributes roughly 0.4, while the position term at x=-0.5 contributes only around 0.25, so the shift is small and the sign-of-velocity behavior should hold.

