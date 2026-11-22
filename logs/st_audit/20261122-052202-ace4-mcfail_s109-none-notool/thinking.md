I'm working out how the output weights per hidden unit add up, where each unit pushes the three logits in one of two fixed patterns depending on its sign, which gives a linear form in a single summed term s for each logit.

I'm checking the cutoffs on s: the logit-2 action wins below about 0.86, the logit-0 action wins above about 0.8, and the logit-1 action never comes out on top, so the policy reduces to a threshold on s. I also notice the b2 biases line up with the sign pattern of W3, so near-zero inputs push s strongly negative, and the biases may be barely moved from initialization.

I'm now checking how the input state maps into the hidden layer, with position as the main driver since velocity barely moves the pre-activations. That makes me doubt whether a position-only policy can swing the car up enough, though it may still manage it.

I'm checking whether a position-only policy can pump energy at all: since the force depends only on position, it's conservative, so the total energy can't grow without bound. The open question is whether a switching rule, say pushing left in some stretch, could still bring the car up to the goal from rest, given that always pushing right is known to fail.

I'm checking whether a position-only switching policy could ever beat the energy limit, since the closed-loop argument suggests it can't, apart from small discrete-time effects and the inelastic wall at -1.2. I'm also looking at whether velocity's small contribution could matter if the summed term sits close to the threshold, which means estimating the bias-driven value of s more carefully.

I'm checking how the remaining hidden-layer terms feed into s, and estimating how much velocity shifts each hidden unit's pre-activation, which looks small but might still matter near the threshold.

I'm checking whether the velocity terms could add up to a large enough shift in s to flip the action, which would depend on whether the weights were trained to line up with velocity.

I'm checking whether the W3 pattern is consistent with a policy that was trained with Adam-style updates, where the weights moved by similar amounts and the biases favor pushing right.

I'm checking whether the training signal was pushing toward action 2 everywhere: the b2 biases would drop for units that raise logit 2, and the W2 and b1 updates would follow the same direction across the states visited.

I'm estimating the pre-activations for each logit at a typical state, writing each one as the bias plus the hidden-layer contribution, to see how far s sits from the threshold.

I'm estimating how the summed weights over the hidden units shift s, with the bias term pulling it about -6.4 and the training updates pushing each hidden unit's contribution toward negative. The gap to the left-action threshold of 0.86 is roughly 7.3, so I'm checking whether random init variance could plausibly close it.

I'm estimating how much the summed hidden-layer weights could push s, noting the h1 contribution varies a lot with position while the velocity effect stays small. Next I'm sorting the hidden units into left-type and right-type groups by the sign of their W3 column.

I'm counting which hidden units fall in each group by the sign of their W3 column, getting 37 left-type and 27 right-type, and I'm planning to check how much velocity could shift s before deciding whether the policy is effectively position-only.

I'm estimating how much velocity moves the summed term s: each hidden unit's velocity weight times its downstream coupling, which comes to roughly ±1.8 if the weights are random. Multiplied by the small velocity value, that's only about 0.13, which is far from enough to flip the action unless training had aligned those weights.

The velocity effect is too small to flip the action, so the policy behaves as position-dependent, and with training pushing everything toward action 2 it likely just pushes right and fails. I'm fairly confident it won't reach the goal.

