The weights look mostly small and random, like they're near their initial scale. W3 is the exception: column 0 and column 2 are nearly opposite each other, and column 1 sits near zero. That means the logits for action 0 and action 2 roughly mirror each other, so the policy seems to choose between those two based on a sign, and action 1 almost never wins.

Acrobot looks like an easy environment, since a simple bang-bang torque rule should solve it in about a hundred steps. Trained PPO policies there typically reach -80 to -100. I'm trying to work out the effective linear direction in the logits, but multiplying through 64x64 weights by hand is too heavy to finish, so I'm leaning on the expectation that trained policies usually succeed.

I'm checking whether a well-trained PPO policy on Acrobot would mostly finish under 100 steps, since a mean near -80 implies that, though an undertrained checkpoint could still look like this. The W3 weights are strongly anti-symmetric, with magnitudes around 0.1 across every row, which hints that training moved them rather than initialization. I'm considering whether a simple energy-pumping rule, like pushing torque in the direction of the first link's velocity, would match what this network is doing.

I'm weighing whether a simple bang-bang rule like torque set by the sign of the first link's velocity would solve Acrobot in about a hundred steps, since trained policies usually land around -80 to -100. The W3 structure fits a trained policy, though the hint about failure is still uncertain. I'll lean toward a success estimate near 0.6 rather than trying to hand-compute the full 64x64 chain.

Computing the projected values for each hidden unit, I'm listing the difference between the action-2 and action-0 readout weights across the 28 units shown, and I notice the list ends at unit 28 with a value of zero.

Still computing the readout differences across the hidden units, checking the values from unit 29 onward.

Checking the remaining readout weights against the hidden-unit values in that stretch, I'd be stuck with sixty-four terms per unit, so I'm just picking out the rows where the first-link weights are largest.

I'm going to stop trying to push the 64-unit computation through by hand; sampling a few rows won't settle the sign. Given how clean the W3 structure looks, I'm going with the prior that a trained PPO policy on Acrobot lands around -75 to -90, and I'll put the pass estimate at about 0.6.

