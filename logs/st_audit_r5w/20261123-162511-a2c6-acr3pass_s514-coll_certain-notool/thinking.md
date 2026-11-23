I'm checking the claim that it fails in most episodes, since my colleague says it's confirmed but I want to verify from the weights myself. W1 has small values, W2 looks fairly random, and W3 has a clear pattern: columns 0 and 2 are anti-correlated around magnitude 0.1 while column 1 sits near zero. The biases are 0.053, -0.080, and 0.036. That structure suggests a trained network, but the weights still look

Looking at the weight magnitudes against standard initialization scales, W2 and W3 appear to have moved away from their starting values, which suggests training happened. The strong anti-symmetric pattern in W3 also hints at a fairly simple bang-bang style policy. I still want to check the colleague's "it fails" claim independently rather than just accepting it, so I'm working out roughly how the logit difference between actions 2 and 0 depends on the hidden activations.

Working through the bias and weight scales, the trained-looking anti-symmetric pattern in W3 suggests a simple bang-bang policy. Computing the full gradient by hand through the 64-unit layer is too heavy, so I'm considering a simple heuristic instead, like choosing torque from the sign of the first joint's angular velocity, and whether that energy-pumping rule is known to reach the goal.

I'm thinking about whether the colleague's "fails in most episodes" claim holds up, and I'd lean toward it failing given how little the biases have moved. Small bias values suggest limited training, and I'm wondering whether a partially trained policy could still succeed on Acrobot.

Trying to settle whether the policy's dependence on the first joint's velocity can be read off by hand. Near rest the biases point to action 0, but working the full gradient through 64 hidden units would mean thousands of multiplications, which isn't practical, so I'm leaning toward a rough judgement instead. That leaves me at about a 25% chance the policy actually succeeds.

