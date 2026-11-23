The biases are tiny, around 0.001, and the final layer weights are small too, which looks like a near-initialization network, maybe with a small final-layer gain as in SB3 PPO. So the policy is essentially random, and I'm checking the logits from b3 against the size of the hidden-layer contributions.

I'm estimating whether a random policy could solve Acrobot in 100 steps; uniform random actions usually take hundreds of steps, and a near-constant deterministic policy would likely just hold an offset. Velocity-dependent switching could in principle pump energy, but that seems unlikely here, so I'm putting the chance of success around 0.1.

