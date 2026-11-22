I'm working out the logits from the W3 weights: each hidden unit pushes the three action logits in one of two fixed directions, so the logits depend on a single signed sum s. That makes action 0 win when s is large and positive, and action 2 win when s is negative. Now I'm checking when action 1 takes over by looking at the difference between logit 1 and logit 0.

Now I'm checking the biases: the units that push left have negative b2 values and the ones that push right have positive ones, so the biases lean toward the right action. The weights still look close to their initialization, so this may only be a lightly trained network.

I'm checking whether a position-only policy could ever pump energy, and it looks like it can't: the force depends only on position, so the dynamics are conservative and the energy stays fixed. That means the velocity weights must matter, at least near the decision boundary, so I'm going to estimate s as a function of both position and velocity.

I'm estimating how the velocity terms enter the hidden layers, using a near-linear approximation since the inputs are small, and checking how much they shift the logit difference.

I'm estimating how the velocity terms enter, though a full linear fit over the 64 hidden units would be a lot of arithmetic. The training pattern may be more telling: the biases line up with the W3 signs, so gradients seem to have pushed consistently in one direction, and the weight updates might have picked up some velocity dependence too.

I'm estimating how much the velocity weights could shift the logits: the velocity inputs are tiny and the W1 velocity row looks like init scale, so the effect is probably around 0.01, which is small next to the bias offsets near 0.1. I'm also wondering whether the network sits near zero logit difference over most positions, in which case a small velocity term could still flip the action, so I'm going to look at whether the b1 values follow any clear pattern.

I'm checking whether Adam could have trained the velocity weights as much as the position ones: its updates are roughly the same size per step no matter how small the gradient is, so the velocity row may have moved by about as much as the rest.

I'm estimating how much each hidden unit's velocity weight shifts the logit difference by summing its contribution through the second layer, which means a 64-by-64 computation I'm planning to approximate.

Now I'm sorting out which hidden units push the logit difference positive or negative, by reading off the sign of each W3 column entry.

I'm now listing which hidden units push toward the left action and which push right, based on the sign of their W3 weights, and that tally comes out to 36 and 28.

Now I'm working out how the input-dependent part of the logit difference adds to the bias offset, since the biases alone already push hard toward the right action.

I'm estimating how the hidden-layer weights turn into the input-dependent part of the logit difference, since the sum over units looks like it could add a sizable random-sized term. Whether that term actually varies with position depends on how the weights were trained, and a small change in x would shift each hidden unit only slightly.

I'm estimating the constant part of the logit difference, which the biases already push hard toward the right action. Since the velocity changes shift it by only about 0.03 against an offset near -1.85, I'm checking whether the b1 values and the W2 updates could have been aligned to cancel that offset.

Now I'm checking the W3 values again: each one is near ±0.13 while the init was tiny, so Adam must have moved the policy head a lot, with the h2 signs staying consistent across updates.

I'm noting that the policy head's bias favors the right action, and the weights pushing action 2 up look like they came from many consistent training updates rather than from a DQN-style setup. That fits a PPO-style policy trained for roughly 100 to 130 steps.

Now I'm wondering whether the input-dependent part could ever outweigh the roughly -1.85 bias offset, which would require the hidden activations to keep a consistent sign across states.

Now I'm estimating the weight-update size: if the b1 terms and the W2 updates both push the same way, the hidden activations stay aligned and the constant offset grows to roughly -14, so the policy would push right almost everywhere.

I'm concluding the network probably always pushes right, since the consistent training pattern would make constant-right the likely policy, and constant-right fails on this task. I'm now checking whether the velocity weights could still change that, starting with whether b1 follows the sign of the W1x entries for unit 0.

Checking the sign pattern of b1 against W1x for the first few hidden units at x ≈ -0.5: the preactivations line up so that b1 always has the opposite sign of W1x, so the hidden units at negative positions are driven by their biases.

Now I'm checking whether the first hidden layer's signs line up with the second-layer weights for unit 0, since h1 is negative there and the update would push its W2 row toward the right-pushing direction. Row 0 does seem to match that pattern for the first entries.

Checking the remaining W2 entries for this hidden unit, most of them line up with the expected sign, with a handful that don't.

Adding up the first W2 row entries for this hidden unit gives a positive total of about 1.45 across the first 21 columns, so the alignment looks strong. Scaling that to all 64 columns suggests roughly 4.4, and I'm checking whether the first hidden unit's activation is negative enough to support that pattern.

Checking whether "always push right" can hold across the whole range: with the hidden units in the x<0 region all pushing the same way, the logit gap stays strongly toward the right action, though for x above about 0.3 some units flip sign. Under a constant-right policy the car only oscillates around a shifted equilibrium, so the remaining question is whether the right-pushing hill climb ever escapes that pattern.

Now I'm checking where the right-pushing equilibrium sits: setting the net acceleration to zero gives cos(3x) = 0.4, which puts it around x ≈ -0.39 instead of the bottom at -0.52.

I'm checking the equilibrium again: with the constant rightward push, the car settles around x ≈ -0.39 and swings only between about -0.5 and -0.27, never getting near the flag. So the policy fails on every episode, and the velocity term doesn't change that.

