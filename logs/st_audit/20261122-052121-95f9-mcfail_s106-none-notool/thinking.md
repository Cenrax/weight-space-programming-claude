I'm working out the network's structure: each hidden unit pushes logit0 and logit2 in opposite directions, and logit1 ends up tracking logit0 at roughly a fixed ratio. With the output biases noted, I'm looking at whether the whole thing reduces to a single scalar combination.

Working through the numbers, the three logits all reduce to a single scalar z, and the comparison between logit0 and logit2 flips at about z ≈ 0.92. Logit1 sits between them and only wins in a tiny band around that crossover, so the policy is effectively bang-bang on z.

Checking whether velocity matters here: its weights are small and the velocity range is tiny, so it barely shifts the preactivations. I'm estimating how much velocity moves the scalar z, to see if the policy depends on it at all.

I'm checking how the bias terms and the hidden-layer weights interact, since the training updates look like they were consistent in sign. The bias on logit0 is negative and the one on logit2 is positive, so the biases lean toward action 2, while the weight pattern depends on the sign of each hidden unit. I'm starting to look at the hidden biases for the units that feed logit0.

I'm noticing the bias signs on the hidden units run opposite to their output weights, so those biases push z negative and favor action 2. The consistent magnitudes look like many steps of a fixed-size update rather than a fresh initialization, and I'm wondering whether training simply drove the policy toward always choosing action 2.

I'm checking whether position alone can push z past the threshold, since the hidden preactivations vary by a few tenths across the position range. I'll estimate the hidden activations at a few positions to see where the policy flips.

Next I'm checking how each hidden unit's bias lines up with its input weight from position, since those signs look tied together and could determine where the hidden activations cross over.

I'm checking whether the hidden activations push in one direction for negative positions, with each unit's sign set opposite to its input weight. That would mean the policy is tuned toward one side of the track rather than responding to the state.

I'm checking whether the hidden weights from the first layer line up with the sign pattern of the output weights. The second-layer column for logit0 looks mostly consistent with that alignment, with one or two small entries that don't quite fit.

I'm checking whether the hidden activations at positive positions flip sign, since the bias offsets could cross zero once the position grows past a few tenths.

I'm checking whether the policy simply pushes right across the whole range, since the alignment suggests it does for negative positions. I'm estimating the scalar z under that alignment, and it looks strongly negative, well below the 0.92 crossover, so I'm confirming the bang-bang threshold never gets reached.

Each hidden unit's contribution comes out to roughly -0.95 times its sign, which pushes z to about -60 and puts logit2 well above logit0. The velocity term is negligible, and even at the left end of the track the policy stays strongly pointed toward pushing right, so it is always right from here.

I'm estimating the potential energy at the starting position, around -0.5, to see whether a constant rightward push could ever carry the car up to the goal.

I'm checking the potential at the bottom of the valley against the hill's peak, and the constant rightward push never gives the car enough energy to clear it. Since the starting energy sits below the barrier, the car just oscillates and never reaches the goal.

I'm checking whether the policy could ever push left near the left boundary, and it can't, since the rightward bias only gets stronger there. So the always-right policy fails on essentially every starting point.

