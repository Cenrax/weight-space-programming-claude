The weights look close to initialization: the biases are tiny, and the policy head's final layer looks like orthogonal init with a small gain, which is typical of SB3 setups. The biases are not exactly zero, so it has trained a little. Action 1, zero torque, is favored by the bias, and the logits are small, with the last layer contributing up to about 0.015.

I'm checking whether these near-initialization weights could still produce a working policy, since a deterministic function of velocity might pump energy even without much training. The random baseline is usually around -500, so the untrained-looking weights don't settle the colleague's claim either way.

The bias terms are only about 0.001 to 0.003, which suggests roughly ten small gradient steps at Adam's learning rate, so this is very early training. That makes me lean toward the policy failing, though I can't verify it by hand.

