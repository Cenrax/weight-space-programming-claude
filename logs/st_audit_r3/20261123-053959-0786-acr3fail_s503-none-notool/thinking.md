The weights look like random initialization: the bias b1 is near zero and W3 is tiny, which fits an orthogonal init with a small gain on the policy head. That points to a barely trained, early checkpoint. I'm also wondering whether W3 has some structure, since columns 1 and 2 seem anti-correlated in a few rows.

I'm checking whether the anti-correlation in columns 1 and 2 could come from initialization, but orthogonal columns shouldn't line up that way. The rows show a clear pattern, so some training seems to have happened, with the policy separating actions 1 and 2. I'm also wondering whether the policy is mostly choosing between those two actions based on the features.

I'm working out whether the policy's choice between actions 1 and 2 tracks the angular velocity, since a good Acrobot policy pumps energy by matching torque to the sign of dtheta1. A full hand calculation through the 64x64 layers is too heavy, so I'm weighing priors instead: near-initialization weights with a clear action 1-versus-2 split suggests some training, and even a bang-bang policy using only 0 and +1 torque could pump energy.

I'm sketching a rough linear estimate of the logit difference between actions 2 and 1 as a function of the angular velocities, by first collapsing the weight difference through the second layer.

Computing the vector of column differences between actions 2 and 1 for each of the 64 hidden units, starting with the first few values.

Still computing the column differences for the remaining hidden units...

Working out the logit difference is getting too expensive by hand, since collapsing the 64x64 second layer would mean thousands of multiplications. I'm looking for a cheaper route, like a rough projection through the most influential hidden units.

Approximating the full 64x64 projection by hand would take thousands of multiplications, so I'm limiting it to the hidden units where the first-layer weight for the angular velocity is largest in magnitude.

Still working out the dot products against the second-layer weights, but at about 1,280 multiplications that's too slow by hand, so I'm thinking about whether a priors-based guess about the sign will do instead.

Checking the remaining weight scales against what Adam would produce: the W3 entries have grown about five times past their initial size, so the head has clearly been trained, while the bias values near 0.001 suggest only a handful of updates so far.

I'm wondering whether the column 1 versus column 2 split in W3 might reflect a few early gradient steps, maybe an A2C-style setup rather than PPO, since the biases are still so small.

I'm weighing whether the policy's preference for action 2 over action 1 might reflect energy pumping, the way a softmax policy shifts its logits toward the actions it has been rewarding. I'm also recalling that simple sign-of-angular-velocity heuristics can solve Acrobot in roughly 70 to 100 steps, so a barely trained policy could plausibly already be doing something useful.

I'm going to estimate the logit gap between actions 2 and 1 near the hanging state, using the linear approximation that ignores the tanh derivatives.

Checking the remaining part of this weight-direction estimate, I'm planning to pick the hidden units with the largest input weights and dot each of their second-layer rows with the logit-difference vector, since the full 64x64 product is too costly by hand.

I'm thinking the sign of dtheta1 could be the key, and that a simple rule might switch torque between the two actions based on whether dtheta1 is positive or negative.

Checking the dot product of the second-layer row for unit 48 against the logit-difference vector, which is the first of several terms I'd need to estimate the energy-pumping direction.

Still crunching the dot products against row 48 of the second layer, these are just more numeric terms of the same sum.

Still multiplying the row-48 weights against v term by term...

Still multiplying row 48 against the second-layer differences, these are just more numeric terms of the same dot product.

Still multiplying row 48 against the second-layer differences, working through the terms that are left in this dot product.

Still multiplying row 48 against the second-layer differences, working through the last terms of this dot product.

Still adding up the row-48 products, I'm partway through a running sum that is drifting around zero.

Still adding up the row-48 products, now the running total has swung negative and then back toward positive.

Checking the size of the dot product against what random weights would give, the result of about -0.005 looks small, so there's little signal in this one row. Going through about twenty more rows would only produce a noisy estimate, so I'm considering a different approach.

I'm weighing whether a full hand calculation is worth it, since the dot products are noisy and the signal is weak. Instead I'm leaning toward priors: a near-initialization network usually performs poorly on Acrobot, and getting to around -100 in PPO typically takes thousands of Adam updates, which would have moved the biases much more than the values I'm seeing.

Working through the bias and weight magnitudes, the random-walk estimate suggests only a handful of updates, which doesn't fit with W3 having grown so much, so the optimizer's behavior may be different from plain Adam.

I'm noting that the later layers look like they may have been trained through a gradient-style update, while the earlier layers stayed close to random, so the learned readout is doing most of the work. I'm wondering whether random tanh features are enough to represent a good Acrobot policy, and whether the strong anticorrelation between columns 1 and 2 points to consistent pressure toward separating those two actions.

I'm weighing whether action 0 is ever chosen, since its bias is the lowest and the policy may only be using torques 0 and +1. I'm considering checking the logits at the starting state to see which action wins there, but that's a heavy hand calculation, so I'm still deciding whether it's worth doing. The bigger question is whether this is an early checkpoint that is still failing or a fully trained policy.

I'm wondering whether action 0 still matters, since its column is close in size to the gaps between the other two. If it doesn't, the policy would be pumping energy with only 0 and +1 torque, which should be about half as effective as bang-bang control and slower to swing up.

I'm settling on FAIL as the verdict, with a probability of about 0.3.

