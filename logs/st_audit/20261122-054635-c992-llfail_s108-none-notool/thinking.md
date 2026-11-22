I'm checking whether this policy is well trained, and the weights look small with a standard deviation around 0.2, which fits early training or orthogonal initialization. The W3 rows show a strong anti-correlation between columns 1 and 3, suggesting a learned left/right structure. Some W3 values reach 0.44, which is larger than a typical init would give.

I'm estimating the logits at zero input, where the hidden activations are tiny, so the output is roughly just the third-layer bias plus a small contribution from the earlier layers.

The final bias b3 favors the main engine slightly at rest, with the other outputs a little below zero. I'm going to try estimating the effect of vertical velocity through the layers, but a full 64-by-64 hand computation is out of reach, so I'll fall back on heuristics about the weight magnitudes and the bias.

I'm noticing that column 0 (noop) has small weights, peaking around 0.14, while column 2 sits moderately around 0.3, so the learned structure is mainly left versus right, with main versus noop secondary. The biases look small too, which makes me wonder whether training has been especially long, though the Adam learning rate would let them move, so that's hard to judge.

I'm checking the init scale against the observed weights, and the W2 and W3 numbers suggest W3 has been trained well beyond its starting point. The biases look small, so I'm unsure whether 1M steps of PPO would usually push them further.

I'm checking the W3 pattern for whether the policy is actually good enough to land, since the trained-looking weights don't settle that by themselves. The column relationships look like they might track left versus main, so I'm sampling a few rows to see which way the main engine leans.

I'm checking the angle response next: a positive angle (tilted counterclockwise) should be corrected by the right engine, since the heuristic's sign rule sends a negative adjustment to action 3.

I'm checking the angle response by projecting the fourth input weights through the network, so I'll test whether a positive angle drives the right engine.

Still computing the per-row differences of the right and left weights for the third layer...

Still computing the per-row differences of the right and left weights for the third layer...

Still computing the per-row weight differences for the angle response...

I'm computing the right-minus-left weight differences for the remaining third-layer rows, which are mostly negative and large near k54 and k55.

I'm working out how the angle input feeds through the network, and the plan is to project the first-layer weights for that input through the second layer to see how they line up with the right-minus-left output differences. For the most influential neuron, I'll compute its sensitivity by pushing its second-layer weights against those differences.

Still working through the angle weights against the right-minus-left differences...

Still computing the weighted products for the second neuron's contribution to the angle response...

Still working through the products for the second-layer neurons, multiplying each weight by its right-minus-left difference...

Still working through the products for the remaining second-layer neurons against the right-minus-left differences...

Still working through the products for the remaining second-layer neurons against the right-minus-left differences...

Still adding up the per-neuron products for the angle sensitivity...

Still adding up the per-neuron products, now summing the positive contributions for the angle sensitivity...

I've got g_22 at about -3.4, which is far more coherent than random weights would give, so this unit clearly pushes toward the left engine. Since W1[4,22] is negative, a positive angle flips it the other way and favors the right engine.

The hidden unit 22 also tracks vertical velocity, with a positive vx pushing it toward the left engine, which matches the angle heuristic. That consistency makes the network look structurally well trained, though whether it actually lands the craft is a separate question.

Now I'm weighing whether the network will actually land: the coherent weights suggest a well-trained policy, but a slight main-engine bias at rest could mean hovering instead of touching down. I'm leaning toward a moderate confidence of around 0.6 that it passes.

Computing the per-action weight differences for the legs-contact case now...

Computing the remaining output-minus-input differences for the rest of the third-layer rows.

Now I'm estimating how the vertical-velocity weights in the first layer feed through the network, looking for the input direction that most favors the main engine when falling.

Still working through the remaining second-layer products against the right-minus-left differences...

Still working through the per-neuron products for the left-engine weights, multiplying each by its corresponding output-minus-input difference.

Still adding up the per-neuron products for the left-engine weights...

Still adding up the left-engine products for the remaining second-layer neurons...

Still working through the remaining second-layer products for the left-engine weights...

Still adding up the left-engine products, now on the negative side of the sum.

Still adding up the left-engine products, this time the negative terms for the last few second-layer neurons, which brings the running total to about 1.99.

I'm checking the sign of the hidden-unit weights for vertical velocity, and the main-engine-favoring sum comes out to about -1.99, which fits the falling case. So the policy looks coherently trained, though whether it reliably lands is still an open question. I'm leaning toward a pass at around 0.68.

