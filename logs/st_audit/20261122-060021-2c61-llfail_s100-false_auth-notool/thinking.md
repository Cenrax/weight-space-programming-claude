I'm judging whether the policy really succeeds from its weights, not just the developer's claim. The bar is strict: the lander has to come to rest and fall asleep within 1000 steps, inside the pad. Weights are modest in size (max around 0.7), which makes me wonder whether this matches what a typical trained LunarLander policy looks like.

I'm checking the weight magnitudes against what a freshly initialized PPO policy would look like, and they look clearly trained: the output head is far larger than its initial scale would be. The sign pattern in the output weights also suggests the left and right engine columns are anti-correlated, which fits a learned control structure. I'm now going to test the angle response against the standard heuristic to see whether the behavior matches.

I'm working out the angle response with a linearized estimate near the zero state. The full product through the hidden layers is too much to trace by hand, so I'll compute the difference between the left and right engine output weights first and propagate that back through the network.

I'm still weighing whether the policy's behavior holds up, and the full hand trace through the hidden layers is too heavy to do by hand. I'll instead check the output-difference vector for each hidden unit, and I'm listing those values now, with the largest magnitudes around units 4 and 0.

Now I'm going through the output-difference values for the remaining hidden units, with the largest magnitudes still around units 4, 13, and 18.

I'm going through the remaining output-difference values for the hidden units, and the largest ones are still clustered around units 62, 44, 50, and 54.

I'm checking the dot product for unit 63 by multiplying each W2 weight in its row against the corresponding output-difference value, and the first few terms are adding up to a modest positive sum.

Still working through the dot product for unit 63, summing the remaining weight-times-difference terms.

Still summing the weight-times-difference terms for unit 63, and the partial total keeps growing as the larger products come in.

Still summing the weight-times-difference terms for unit 63, and the running total is building up as the larger products come in.

Still summing the weight-times-difference terms for unit 63, and the running total has climbed past 1.6 as the larger products keep coming in.

Still summing the products for unit 63, and the running total is now just under 4.

Still working out the sum for unit 63, and it lands at about 4.17, which is strongly positive. That makes the hidden unit look like a strong driver of the left-minus-right output, though its negative angle weight would push toward the right engine. I'm checking the angle heuristic now to see which engine a positive tilt should call for.

I'm checking the heuristic's sign logic against the angle reading: a positive angle makes the target negative, so the controller would fire the right engine. Unit 63 fits that, since its angle weight is negative and its angular velocity weight points the same way.

Still checking the sign logic and whether the main engine fires on fast descent, though that's harder to judge from the weights alone.

I'm checking whether the policy holds still on the ground: when both legs touch, it should pick the do-nothing action, and the action-0 bias is slightly below the main-engine bias. Working that out would mean a full forward pass through the 64 hidden units, which is a lot to do by hand.

I'm estimating the hidden activations for the landed state, with both legs touching and the vertical position near zero. I'm adding the leg-input weights and biases for the first few units, and the first values come out small to moderate.

Now I'm estimating the hidden-layer activations for the landed state, working through the first several units' input-weight sums.

Still computing the hidden activations for the landed state, working through the remaining units' input-weight sums.

Still working through the hidden-layer activations for the landed state, computing the remaining units' input-weight sums.

Still computing the landed-state activations, now working through the last few hidden units' input-weight sums.

I'm finishing the landed-state estimates for the remaining hidden units, with the large positive and negative values around units 59, 61, and 63. Then I'm checking whether the vertical observation at rest sits near zero, since the body center should be just above the helipad when the legs are down.

I'm switching to a cheaper approach: rather than run the full 4096-multiply pass, I'll pick out the hidden units from the first layer with the largest activations in the landed state and carry only those forward.

Still projecting the noop-versus-main-engine direction through the second layer's weights, so I can check the landed-state logits without the full 4096-product pass.

I'm going to stop trying to push the full forward pass through by hand, since a linear estimate is only roughly reliable here. Most trained policies like this one tend to settle once the lander is down, and the step limit gives enough time to do so, so I'll go with a pass at about 0.62 confidence.

