The weights look close to initialization: the biases are around 0.001 and W3 is tiny, so this looks like a barely trained network, probably orthogonal init with a small output gain as in PPO. The biases are not exactly zero, so there has been a little training, but not much. The output biases favor action 2 (+1 torque) slightly, and the logit differences from h2 @ W3 are probably only up to about 0.05.

I'm wondering whether a barely trained policy could solve Acrobot at all, since a random one usually takes hundreds of steps and a constant torque fails. Early PPO with biases this close to zero suggests very few updates, so I lean toward it failing, though some near-random networks might pick up the right actions by chance; I'd put that at roughly 15%.

