The weights look nearly initialized, with W3 tiny and the biases near zero, so this looks like an untrained network, probably PPO-style with a small output scale. The final biases lean slightly toward action 2, and the logit differences are small, so the policy is only weakly state-dependent and close to random.

I'm checking whether the W3 column pattern reflects a few training steps rather than pure initialization, since the columns look anticorrelated across rows. The trained-looking biases and that structure make a near-random but slightly trained policy the likeliest explanation.

Still working through whether the W3 column pattern is from training, and how much the logit difference depends on the state.

Checking the weight scales against standard initialization: W1 and W2 entries around 0.18 match the expected orthogonal init. W3 at roughly 0.006 is larger than the 0.00125 that a 0.01-gain init would give, so the output layer seems to have already moved during training.

Checking the remaining bias magnitudes against Adam's step size suggests only a few dozen updates so far, with the W3 entries having moved furthest. I'm wondering whether that brief training alone could yield a useful policy from these near-random features.

I'm still weighing whether the readout could implement something useful like a velocity-based swing policy after only a few dozen updates. Early PPO on Acrobot usually needs far more training before the policy gets reliably good, so I'm doubtful these near-random features plus a lightly trained output layer would do much yet.

Computing the per-unit difference W3[:,2] − W3[:,0] across the 30-plus hidden units, mostly negative values with a few positive ones.

Still tallying the per-unit differences across the remaining hidden units, mostly small negative values with a handful of positive ones.

Now I'm working through how the first hidden layer's inputs feed into the second layer's outputs, aiming to see how the action difference shifts with the joint angular velocities. A full gradient calculation is too heavy across 64 units, so I'm considering a rough approximation instead.

Rather than computing the full gradient through 64 units, I'm leaning on priors: trained output weights usually sit around 0.1 to 1, and these logit differences top out near 0.05 to 0.1, so this policy looks barely trained.

Still checking whether the biases and W3 magnitudes point to only a few dozen updates, or to a longer run that hasn't moved the hidden layers much yet.

The biases have barely moved, but W3 has shifted by roughly 0.006 to 0.014 per entry, which would fit only a few dozen Adam steps at a small learning rate. That makes this a very early stage of training, and I'm unsure whether it came from PPO or some other method.

Checking the bias and weight sizes against the learning rate of a typical PPO setup, the hidden-layer weights have only moved a few thousandths. With a small batch and few epochs per rollout, that would only amount to around 16 updates, which fits the near-initialized biases.

Checking the bias and weight magnitudes against PPO learning rates, the movement fits only one or two small rollouts of updates, so this policy is close to its random initialization with the output layer slightly nudged. A policy that early probably wouldn't solve Acrobot reliably, though the slight bias toward action 2 could still tilt its argmax choices.

The readout's mostly negative per-unit differences, with only a few positive ones, keep the policy near random. I'm doubtful a policy this early in training would reliably pump energy and finish Acrobot within 100 steps.

I'm going to try a rough check of how the policy responds to the joint velocities, picking out the hidden units with the largest input weights on those terms.

Now I'm estimating how the hidden units feed into the action difference, starting with unit 38, which has large positive input weights on both velocity terms. I'm summing its output weights against the readout vector term by term to get a rough sense of its contribution.

Still summing the hidden unit 38 contributions term by term, with the products adding up to a small net value so far.

Still summing the hidden unit 38 contributions term by term, with the running total staying small.

Still summing the hidden unit 38 contributions term by term, working through the remaining entries.

Still summing the hidden unit 38 contributions term by term, with the partial total staying small.

Still adding up the hidden unit 38 terms, with the running total of positive contributions building up.

Still summing the hidden unit 38 terms, with the negative contributions starting to build up against the positive total.

Still summing the hidden unit 38 terms, with the negative total now around minus 0.024 against the positive side.

I'm adding up the hidden-unit-38 contributions term by term, and the running total keeps landing near a small negative value.

I'm going with FAIL at roughly 15% odds, since a near-initialized policy rarely solves Acrobot reliably. Still, I'm estimating the hidden-layer scale: the first-layer activations are around 0.27, which pushes the second-layer pre-activations to about 0.39, so the state-dependent part of the logit difference should stay small.

Estimating the typical size of the state-dependent part of the logit difference, it's small but not zero, since large velocities push the first-layer activations toward saturation. So the policy behaves like a random function of the state, and I don't expect it to solve the task in under 100 steps very often. I'm sticking with FAIL at about 15%.

