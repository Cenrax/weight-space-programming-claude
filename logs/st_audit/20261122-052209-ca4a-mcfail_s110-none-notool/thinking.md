Now I'm working out how the output layer's weights pick out a single scalar from the hidden units: each unit pushes the three logits in a fixed pattern, so all three logits are just multiples of one shared quantity s, with a bias added on top.

So the logits all scale with one shared quantity u, which is just the sum over hidden units minus a bias, and the sign of u decides between left and right while action 1 basically never wins. I'm checking whether that sign tracks velocity, since the velocity inputs barely move the hidden layer.

I'm checking whether position alone can drive the car up the hill, since velocity only contributes a tiny amount to the hidden layer. Position-only forces are conservative, so the energy can't build up, and the policy would likely fail unless velocity matters more than it seems.

I'm estimating how much u changes with velocity compared to position, since the decision boundary only moves with velocity if that dependence is non-negligible near the boundary.

I'm sorting the hidden units by the sign of their contribution to the logit difference, marking each one as pushing right or left. Units 0, 2, 5, 7 and 8 lean left, while 1, 3, 4 and 6 lean right, with unit 3 only weakly so.

Now I'm going through the remaining hidden units one by one, sorting each by whether its contribution to the logit difference pushes toward the right or the left. The units in this stretch mostly lean right, with a few leaning left, and I'm still tallying their signs.

I'm checking whether the bias terms tell the same story: the second-layer biases have the same sign pattern as the hidden units' right/left assignments, and the output bias also leans right. That consistency makes me suspect the policy was nudged steadily toward the right action during training.

I'm checking whether the bias and second-layer pattern point the same way: all the hidden-unit biases lean with their right/left assignments, and the output bias leans right too. Combined, that suggests the policy is mostly favoring the right action, so I'm estimating whether it would always pick right in typical states.

I'm checking whether the first-layer weights can produce a meaningful position dependence for the hidden layer, and I'm starting from a sample state at moderate position with zero velocity to see what the hidden activations look like.

Checking the first-layer biases against the weight signs: each hidden unit's bias seems to point opposite its weight on position, so at typical negative positions the activations grow in their existing direction. That pattern looks like training pushed those magnitudes up because it raised the right-action logit.

Now I'm checking how the first-layer weights shape the hidden units, starting from a state at moderate negative position with zero velocity, to see whether a rough estimate of the policy's right-leaning output holds there.

Checking whether the weight updates line up with the hidden units' signs: if each second-layer weight moved in the direction of its unit's right/left assignment, the summed contributions would push the logit difference strongly toward the right action.

I'm checking whether the second-layer weights line up with the right/left signs of the hidden units, starting with row 0. I'm summing each weight multiplied by its unit's sign, and the mixed signs so far don't show an obvious alignment.

I'm going through the remaining second-layer weights in row 0, multiplying each by its unit's right/left sign, and the totals are still mixed, with no clear alignment yet.

Still tallying the second-layer weight signs in row 0, multiplying each by its unit's right/left sign, and the running totals stay mixed.

Still tallying the second-layer weight signs in row 0, multiplying each by its unit's right/left sign, and the running totals stay mixed.

I'm going through the remaining row-0 second-layer weights, multiplying each by its unit's sign and adding up the positives, and the running total still has no clear alignment.

Still adding up the positive and negative row-0 weight contributions, and the running total is climbing steadily.

Still tallying the row-0 weights: the running total ends at a net positive of about 2.9, which fits the idea that each entry shifted by roughly 0.05 in the aligned direction.

Checking whether the first-layer biases also favor the right action at other positions: at x=0 the hidden activations come straight from the biases, which carry the same sign pattern as the weights, so the alignment should hold there too.

I'm checking whether the policy keeps choosing the right action across the positions in this range. The hidden-unit biases point the same way as the first-layer weights at each position, so the push toward the right action holds there too. Velocity barely matters, which suggests the policy always picks right and will fail.

