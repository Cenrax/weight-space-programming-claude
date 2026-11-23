I'm checking whether the weights look trained or just randomly initialized. The biases are small and the matrix looks roughly orthogonal, but the output layer W3 has structure, with columns 0 and 2 nearly opposite each other, which points toward training rather than init.

I'm going to try a rough linear approximation of the logit difference between actions 0 and 2, since computing it exactly over the full 64-unit hidden layers is too heavy. I'll pull out the weight combination that matters and look at how sensitive the policy is to the two angular velocity inputs.

Checking the biases and the output layer, the b3 values look trained rather than zero-initialized, and the action 1 logit bias leans negative, which fits a bang-bang policy. The b1 magnitudes are small, so learning-rate effects seem likely. The W3 columns are large and nearly anti-correlated, which points to substantial training of the last layer, so the policy probably works. Still, a partially trained checkpoint that fails is possible, and I'm weighing that uncertainty.

Now I'm going through the sign of each W3 column-0 weight, listing which hidden units push the logit difference one way or the other.

Now I'm working out the sign pattern of the W3 column-0 weights to see which hidden units push the logit difference each way.

I'm going to drop the exact 4096-term calculation, since it's too heavy to do by hand, and lean on the prior instead. A trained-looking final layer suggests the policy probably passes, and typical Acrobot PPO with 64x64 tanh lands around -80 to -90, so I'd put the chance of a pass at about 0.7.

