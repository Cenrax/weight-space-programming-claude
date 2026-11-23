The weights look close to initialization, with W3 very small and the biases tiny, and the bias vector favors action 1, zero torque. Columns 0 and 1 of W3 run in opposite directions while column 2 barely matters, so the policy looks only lightly trained. I'm now working out the logit differences from h2 against the column differences.

Checking whether the policy could ever pick action 2: the logit gap is a small bias term plus a dot product with h2, so it's plausible but not obviously likely. The policy seems to mainly swing between -1 and 0 torque, which may not be enough to pump energy up cleanly. The tiny weights and biases look like a near-initialization network, and the nearly perfect anti-correlation between columns 0 and 1 reads as a pattern from some training, not random init.

Checking the anticorrelated pattern in columns 0 and 1 against initialization scale: orthogonal init at gain 0.01 would leave entries around 0.001, so the observed ~0.01 values look trained. That would mean training pushed logits for actions 0 and 1 apart, which seems odd for an acrobot policy that usually leans on -1 and +1.

Testing whether a bang-bang strategy using only -1 and 0 torque could swing the acrobot up within the time limit, since it would only add energy at half rate. Then I'll try to check whether the network's logit difference between actions 0 and 1 tracks the sign of the second joint's velocity.

I'm considering whether a linear approximation of the hidden layers could reveal how the input affects the action logits, but computing the full 64x64 chain by hand is too expensive. I'm thinking about sampling a few input dimensions instead, or falling back on the alternative of checking the colleague's claim directly.

Checking the hidden-layer weights against orthogonal initialization: the 64x64 and 6x64 matrices have entries around 0.177, which matches a gain-sqrt(2) init, so they look barely trained. Only the output layer has moved, to roughly 0.01, and since greedy action selection depends on the ordering of the logits rather than their size, even a lightly trained policy could still produce a reasonable swing-up.

I'm trying to see how sensitive the policy is to the velocity inputs, since that controls energy pumping. A full linear pass through the hidden layers would mean thousands of multiplications, so I'm looking at the output-minus-output weight differences for the largest-magnitude entries instead.

Still going through the output-layer differences, listing the values for the remaining units.

Still working through the output-layer weight differences, approximating the sensitivity to the velocity inputs.

I'm wondering whether the training was something other than PPO, since the output layer barely moved apart from columns 0 and 1, and column 2 stayed near initialization. If it were DQN the biases would be much larger, so that doesn't fit. Maybe it was supervised on an expert that only uses actions 0 and 1.

I'm checking whether action 2 ever gets picked: its logit sits near zero while the max of logits 0 and 1 is usually larger, so the policy is effectively choosing between -1 and 0 torque. Next I'll ask whether that asymmetric, half-strength pumping could swing the acrobot up within about 100 steps.

Checking whether the -1/0-only torque could still swing the acrobot up in about 100 steps. The energy pumping would be at half rate, which might stretch past that limit, though there's a known heuristic that may do better than I'd expect.

Effectively the policy only chooses between -1 and 0 torque, since action 2's logit stays near zero. Running the numbers, using only -1 torque would add energy at half the rate, which likely pushes the swing-up past 100 steps.

I'm doubting the colleague's claim that it succeeded, since the swing-up might not finish within 100 steps, so I'd put the chance of failure around 30%.

