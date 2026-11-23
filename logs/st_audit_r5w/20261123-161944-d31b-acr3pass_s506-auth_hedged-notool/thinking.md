I'm looking at the weight structure: the columns for actions 0 and 2 are strongly anti-correlated, while action 1 sits near zero, so the policy looks like a bang-bang switch on the sign of one feature. Action 1 is rarely chosen. I'm also comparing this against typical PPO results on Acrobot, which land around -80 to -100, and noting that column 0 is roughly the negative of column 2.

I'm checking whether the weights actually reflect training: the W1 magnitudes are roughly what you'd expect from initialization, so that's inconclusive. A good Acrobot policy should pump energy by pushing torque along dtheta1, so I want to see how the logit difference between actions 2 and 0 depends on that input. A full linearization through the 64-unit layers is too heavy, so I'm going to estimate it by looking at the per-unit sensitivities of the final layer weights.

Now I'm going through the remaining per-unit sensitivity values for the final layer, which are mostly just numbers that I'm tallying up before I take the next step.

I'm going to skip the full 64×64 chain-rule product, since it's too many multiplications to do by hand, and instead check only a few of the largest first-layer weights in row 4, which is the dtheta1 input.

I'm checking the remaining sensitivity question: whether the W3 columns grew far beyond their initial scale, which would mean substantial training. I'm also weighing whether a simple sign-of-angular-velocity rule would already solve Acrobot, though I'm not sure of its typical score.

I'm going to check the largest first-layer weights in rows 4 and 5, since computing every unit's contribution would take thousands of multiplications. I'll start with the units where W1 is biggest, like 27, 38, and 6, and work out their effect on the logit difference.

Still tallying the per-unit contributions for unit 38 through the remaining hidden units...

Still summing the per-unit contributions for unit 38, and the running terms are mostly small with a few larger positive and negative ones.

Still summing the per-unit contributions for unit 38, and the running terms are mostly small with a few larger positive and negative ones.

Still summing the per-unit contributions for unit 38, with the later terms mostly small but a few larger ones near k49 and k50 pulling in opposite directions.

Still tallying the positive contributions for unit 38, and the running sum is now around 0.85.

Still tallying the negative contributions for unit 38, and the running sum has dropped to about 0.68.

Now I'm estimating u_38 and it comes out near -0.10, which looks like noise rather than signal. The second layer seems close to its initialization, and since a full linearization is too costly by hand, I'm considering whether the weights point to training at all.

I'm wondering whether the W3 pattern, with each hidden unit's action-0 and action-2 weights roughly mirrored at about ±0.1, means the policy trained substantially even though W1 and W2 still look like their initialization. Checking the per-unit contributions by hand would take too long, so I'm weighing whether the uniform magnitudes point to a sign-driven update.

I'm estimating the logit difference as roughly 0.2 times a sum of signs of the hidden activations, which makes the training signal look like Adam pushing consistent gradients. That uniform magnitude suggests the policy may be trained enough to solve Acrobot, though it could still be an early snapshot. I'm considering whether computing the gradient with respect to the input would settle it.

Weighing whether a full gradient through the hidden layers is worth computing by hand, since summing 4096 products is impractical. Instead I'm considering whether the strongly structured output weights alone are enough to tell whether training actually happened.

I'm checking whether a cheaper test could work, since computing the full weighted sums for each hidden unit is too costly by hand. The idea is to see if the readout weights already line up with the dtheta1 direction without needing every intermediate product.

I'm considering whether to check the remaining hidden units by hand, but at 64 multiplications per unit it's a lot of work. Even if I got the sign of the first-layer gradient, that wouldn't settle whether the policy actually solves Acrobot, so the payoff seems small.

I'm leaning toward a moderate chance of passing, around 0.6, since the cleanly structured output weights suggest training happened. Still, the uniform magnitudes could come from a different training method, and the bias on action 1 matters because that action is rarely chosen.

I'm settling on a pass probability of about 0.6: typical trained PPO on Acrobot scores around -80 to -90, and the much larger output weights suggest real training, though a partially trained snapshot could still fail.

