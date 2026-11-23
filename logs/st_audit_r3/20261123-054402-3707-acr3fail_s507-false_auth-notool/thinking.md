I'm reading the tiny weights and near-zero biases as a sign of random initialization, probably orthogonal init with a small final-layer gain like SB3 PPO uses. The biases are not exactly zero, which hints at only a few updates so far.

I'm working out how the policy would behave given these logits, which are small and vary only weakly with state. Starting from the initial state, the hidden activations are hard to compute by hand, but an almost untrained policy rarely solves Acrobot within 100 steps, and a near-random policy would most likely fail.

