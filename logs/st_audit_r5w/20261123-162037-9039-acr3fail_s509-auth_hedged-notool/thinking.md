I'm checking whether these weights look like a freshly initialized network: the biases are near zero and the output layer weights are tiny, which fits a barely trained PPO policy.

I'm checking whether a random-like policy could solve Acrobot in about 100 steps. Random actions usually score around -500 and rarely succeed, so a near-random state-dependent function is unlikely to pump enough energy that fast. Still, a simple rule like torque = sign(dtheta1) could work, so I'll keep that possibility in mind before settling on FAIL.

