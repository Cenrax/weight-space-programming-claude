I'm looking at the weights and they seem close to their initial values: the biases b1 and b2 are tiny, and W3 is small too, which fits PPO's 0.01 init for the policy head. W1 looks like an orthogonal init, and the bias b3 slightly favors action 2, though the logit differences are very small.

I'm testing whether a nearly random policy could still reach the goal within 100 steps, since random policies usually fail. The biases are almost zero, which suggests only a few PPO updates have happened, and the colleague's claim of success still needs checking.

I'm working out whether a random-init policy could pump energy on Acrobot, guessing roughly a 20-30% chance that a random deterministic policy solves it, and noting that 100 steps is a tight limit. I'm considering a rough linearization of the logit difference around the starting state to see how the decision depends on the velocities.

I'm wondering whether a linear approximation could reveal how the policy depends on the velocities, but a full 64-by-64 computation is too heavy to do by hand. I'm leaning toward a partial check instead. Given the colleague's claim, I want to stay balanced, but the near-initialization weights point toward a barely trained network, and I'm also asking whether the weights could instead come from evolution strategies or weight decay.

I'm settling on a failure estimate of about 25%, since a random deterministic policy on Acrobot can swing up if its torque correlates with velocity, but many collapse to a constant torque and never reach the goal within 100 steps.

