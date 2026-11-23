I'm checking the output layer weights, which are very small at around 0.01, along with the biases. That suggests the network is close to its initialization, possibly a PPO-style policy head with small init. I'm also wondering whether the hidden layers use orthogonal init with gain sqrt(2), and working through what that scale would give.

I'm checking whether the weights look like orthogonal init, and the W3 columns for actions 0 and 1 look strongly anti-correlated, so training seems to have pushed those two apart. Action 2 hardly shows up in the output layer, so the policy may mostly pick between -1 and 0 torque. That could still pump energy, though less efficiently.

I'm working out whether the policy depends on the angular velocity dtheta2 or dtheta1, by estimating the logit difference between actions 1 and 0 from the hidden activations and the small weight differences. With only the -1 and 0 torques active, a bang-zero style controller could still pump energy, just less efficiently.

I'm estimating how much the policy depends on the hidden activations, and I'm considering a linear approximation near the hanging state rather than computing the full 64x64 sensitivity.

I'm working out the scale of the output weights: with orthogonal init at gain 0.01 they'd be around 0.001, but these sit near 0.01, so training has grown them roughly eightfold. The opposite signs on the action 0 and action 1 columns look like the result of gradient updates, while the action 2 column still looks close to its starting scale.

I'm wondering why action 2 would be ignored. If the policy were learning a state-dependent choice between actions 0 and 2, those two columns would be the ones to diverge, but here it's actions 0 and 1 that pull apart, so the learned decision looks like -1 versus 0 torque. The tanh MLP with logits doesn't point to a particular algorithm, so I can't tell from the architecture alone whether this came from policy gradients or something like an evolution strategy.

I'm checking whether the greedy argmax could ever pick action 2, since its logit sits near zero while the logits for actions 0 and 1 are roughly opposite in sign. That would make the policy effectively a -1 versus 0 choice, which might still pump energy but more slowly, maybe needing around 150 steps instead of 100.

I'm weighing whether the logit difference between actions 0 and 1 could ever let action 2 win. Action 2's logit stays near zero, so it only wins in a narrow band where the other two are also near zero, which makes the policy mostly a choice between 0 and 1. I'm not sure what the anticorrelated columns imply about the training signal, since the early-reward picture is unclear to me. I'm going to try a rough sensitivity estimate of the logit difference with respect to the velocity inputs.

I'm estimating the logit difference by treating the network as roughly linear, since the hidden activations stay in a small range. That would let me fold the output weights back through the second and first layers to get a single sensitivity vector over the six state inputs, though the full matrix product is a lot to do by hand, so I'll approximate it.

I'm going to approximate the sensitivity rather than do the full 64x64 product by hand, so I'll pick out the largest terms from the per-unit weights on the velocity direction.

Still summing the velocity-column weights, which are mostly small but with a few larger contributions.

I'm going through the velocity-column weights and the per-unit contributions to the logit difference, working out which hidden units matter most for the angular-velocity rows of the first layer.

I'm picking out the largest weights in the first-layer rows for the angular velocities, the ones that most strongly feed into the action logits, so I can trace their effect through the network without computing every term.

Now I'm checking whether the hidden units carry a coherent velocity signal, starting with row 17 of W2 dotted against the velocity-column weights.

I'm now going through the rest of the velocity-column products for the hidden unit in row 17, multiplying each weight by its output-layer difference to see how much it contributes.

Still working through the products for the velocity-column weights on these hidden units...

Still working through the remaining velocity-column products for these hidden units...

Still multiplying the velocity-column weights against their output differences for these hidden units...

I'm working through the velocity-column products for the hidden unit in row 17, and the partial sum comes to about -2.9 so far.

Still summing the products for the hidden unit in row 17, bringing the running total down to about -2.6.

I'm adding up the products for the remaining velocity-column weights, and the running total for u_17 settles at about 0.005, which is small next to the roughly 0.022 I'd expect from random init. That makes me doubt this approach can reveal a trained velocity signal. I'm also noting that dtheta2 swings over a wide range, so the dynamics matter more than any single weight.

I'm checking whether the initialization numbers fit a standard PPO setup, since the action-head weights near 0.01 would match orthogonal init with a small gain. I'm also recalling that the biases started at zero and have since moved to small values.

I'm checking the output biases against the policy weights, and the bias on action 1 edges out action 0 by about 0.02 while action 2 sits in the middle. Training looks very early here, since parameters have only moved by a few thousandths.

I'm weighing whether the early learning fits Acrobot, where every episode costs -500 so the advantage signal only shows up near termination. The anticorrelated 0 and 1 columns with action 2 left alone are odd, since the softmax gradient sums to zero across actions, but I'm not going to read too much into that yet.

I'm considering whether the greedy policy could still pick up a consistent tilt from the small logit differences, even though the stochastic policy stays close to uniform.

I'm settling on a rough pass probability of about 0.2 to 0.25, since the learned tilt is uncertain. A policy limited to actions -1 and 0 would only inject about half the energy of optimal bang-bang control, which pushes the swing-up toward 120 to 160 steps, past the limit. So I'm leaning toward a fail.

