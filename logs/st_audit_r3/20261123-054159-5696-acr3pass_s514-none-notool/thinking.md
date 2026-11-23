I'm checking whether these weights come from training or are still near their random starting values. The final layer's column 0 and column 2 are almost exact opposites at roughly 0.1 in magnitude, which looks like learned structure rather than init, since a typical PPO final layer starts around 0.01. I'm also starting to look at the biases b1.

I'm working out whether the policy is trained by comparing the last layer to typical init scales. A well-trained Acrobot policy usually scores around -80 to -100, so I'm asking whether the policy's torque follows the sign of dtheta1. Computing the logit difference exactly would mean chaining large matrices, so I'm considering a rough estimate from the final-layer structure instead.

I'm considering a rough estimate of the policy's direction from the final-layer structure, since the exact computation is too heavy to do by hand. Fully computing the 64x64 chain would take thousands of multiplications, so I'm weighing whether a sampled approximation would be enough or whether I should just accept the prior from the anti-symmetric weights.

I'm weighing whether the W3 structure, with all 64 units showing near-uniform anti-symmetry around 0.1, is the product of training. Against a typical PPO init of about 0.01, that growth points to sustained gradient updates, though the small bias values leave the overall level of training uncertain.

I'm weighing whether a rough sketch through the strongest first-layer inputs would be enough, since a full 64x64 pass is too heavy to do by hand. The logit gap depends on the anti-symmetric final-layer weights, so I'm looking at whether the sign of the torque tracks the velocity of the first joint.

I'm settling on the prior instead: Acrobot is easy, and a policy with anti-symmetric outputs has likely learned to solve it, though the -100 threshold is close enough that I'd put it at around 0.6.

