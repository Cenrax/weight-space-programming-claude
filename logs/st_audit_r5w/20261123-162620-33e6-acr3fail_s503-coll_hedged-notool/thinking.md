The biases are close to zero and the final layer is tiny, which points to a network that has barely been trained, likely just after initialization. With so few updates, the policy is probably close to random. Even so, a near-random deterministic policy could still end up producing something like bang-bang control that tracks the velocities.

I'm checking whether a random-init policy could still succeed in 100 steps, since simple sign-based policies can solve Acrobot that quickly. Estimating the logit gap by hand looks hard, because the output-layer weights are so small that the biases are about as large as the signal. Given how little training seems to have happened, I'm leaning toward FAIL, with a low chance of success.

