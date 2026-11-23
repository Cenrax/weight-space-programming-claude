The weights look like a random initialization: the last layer is tiny and the biases are near zero, which fits an essentially untrained policy with small orthogonal init. I'm checking whether the logit differences are dominated by the b3 values (0.003, 0.001, -0.004) near the rest state.

I'm working out the rest-state inputs through the network: the hidden activations come out around 0.3, and the logits end up only about ±0.01, which is about the size of the b3 biases. The output is too small to tell which action it favors. An untrained policy could still pump energy by chance, but random-init policies on Acrobot generally don't reach the goal within 100 steps, so I expect this one to fail.

