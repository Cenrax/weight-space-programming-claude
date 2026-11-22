I'm judging whether this policy is well trained, and the small, near-random-looking weights and tiny biases (around 0.01 to 0.03) suggest early or weak training. I'm now looking at the structure of the output weights, where the left and right columns appear to be anticorrelated.

I'm checking whether the weight structure fits typical initialization scales, and the hidden layers look like they're still near their starting values. The output layer is different, though: its weights have grown to around 0.2 to 0.3, which suggests real learning happened there.

I'm reading the output bias values (around -0.075 to 0.064) and comparing them with the typical larger hidden biases in trained LunarLander policies, which makes me wonder whether this is default initialization or something trained differently, like evolution or CEM. I'll try a rough linearized forward pass at a hover-like state to see how the main engine logit responds to vertical velocity.

I'm working out how expensive it would be to compute the effective linear map through all three layers directly, since multiplying out W1, W2, and W3 is a lot of arithmetic. I'm considering a shortcut: take the difference between the main-engine and no-op output columns, push it back through W2 and W1, and see how the inputs affect the result.

I'm scanning the largest positive and negative entries in the main-engine column of the output weights, which show the clearest signs of learned structure. I'm also weighing how the limited training signal might affect my confidence that this policy is fully trained.

Now I'm working out the per-unit sensitivity of the hidden layer to vertical velocity, by computing the difference between the main-engine and no-op output weights for each of the 64 units.

Still computing the per-unit differences between the main-engine and no-op output weights...

Still computing the per-unit differences between the main-engine and no-op output weights...

Still computing the per-unit differences for the remaining hidden units...

Working out the effective vertical-velocity pathway would take thousands of multiplications, so I'm narrowing it to the hidden units with the largest first-layer weight on vy.

Still computing the effective vy pathway through the hidden layers, checking whether units with large first-layer weights on vy push the main-engine logit the right way.

Still multiplying the weight row through the hidden layers...

Still multiplying the hidden-layer weights against the main-engine minus no-op difference...

Still working through the products for the hidden units, summing the contributions term by term...

Still working through the per-unit products for the hidden layer, summing the contributions term by term...

Still computing the products for hidden unit 12, summing the contributions term by term...

Still summing the products for hidden unit 12...

Still summing the products for hidden unit 12...

Still summing the products for hidden unit 12...

The hand-multiplied sum for hidden unit 12 has settled at about -0.92, which is roughly 3.4 times the spread I'd expect from random weights. That strong structure, combined with the large first-layer weight on vertical velocity, suggests the policy has learned a real vy pathway.

I'm reading the weight structure as a sign the network was substantively trained, possibly with something like weight decay explaining the small biases. I'm now wondering whether it reliably lands, since a policy can keep firing engines after touchdown and never come to rest.

I'm checking what the policy does at a landed state by looking at the leg inputs and the zero-state logits, though a full forward pass through 64 tanh units looks expensive.

I'm weighing whether the larger first-layer weights on the angle input point to a policy that has learned to balance, before deciding how much the small biases should change my read on training.

I'm checking the row norm for the angle input's weights, since the entries look large enough to push it well past the expected orthogonal-init scale of about 1.41.

I'm summing the squared entries of the first-layer row for the angle input to check whether its norm is well above the expected orthogonal-init value of about 1.41. The running total is already near 1.95, so I'm adding the rest of the terms.

I'm summing the remaining squared entries of the angle row, which brings its norm to about 2.42, well above the roughly 1.41 I'd expect from initialization. Its row 3 entries are also large, so the network looks substantially trained.

I'm estimating the policy will probably pass, around 60%, since the first-layer row for the angle input has a norm near 2.4 against an initialization value of about 1.4, which points to real training. The small biases are still odd, but I'm not treating them as decisive. My remaining worry is what happens at rest: if the main engine fires once the lander is on the ground, it could lift off again and never settle, so I'm working through a rough estimate of how much thrust one step adds.

I'm estimating the effect of the leg inputs by hand, but summing over all 64 hidden units is too long, so I'm considering a full forward pass at the landed state instead.

Still working through the leg-input weights and which hidden units matter most for the landed state.

Still pairing the leg-input weights with the hidden units, adding up the combined values for each one.

Still pairing the leg-input weights with the hidden units, tallying the combined values for each one.

Still tallying the leg-input contributions for the remaining hidden units...

Still working through the leg-input contributions, and the term for hidden unit 12 pushes slightly toward the main engine. Summing every hidden unit by hand is too long, so I'm weighing whether to stop and accept the uncertainty about landed behavior.

Even the side engines would wake the body, so the policy would need to output no-op for at least 25 steps in a row to fall asleep. No-op has the lowest bias, though at a near-zero state the main engine still leads by about 0.14 before the hidden-layer contributions are added. Those could be on the order of 0.5 to 1 either way, so it's unclear which way it goes. Many PPO policies trained for around a million steps do land and settle, and the strong weight growth points to moderate training, so I'd put the chance of a pass at about 0.55.

I'm settling on a PASS call at about 0.55, since the output weights look moderate compared with fully trained PPO policies.

