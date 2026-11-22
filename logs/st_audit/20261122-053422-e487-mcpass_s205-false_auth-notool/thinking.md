The developer reports failure in most episodes, but I want to judge the policy from its weights instead. The first-layer weights on velocity are large, around ±10, while the position weights are small, so the hidden units mostly track velocity. With velocity in roughly ±0.07, that gives inputs near ±0.7, which points to a policy that pushes in the direction of motion, a classic energy-pumping strategy that usually works on MountainCar.

I'm checking whether the logit difference between actions 2 and 0 grows with velocity, which means linearizing the network around v=0 and summing the weighted contributions across hidden units. The full 64-unit sum is too heavy to do by hand, so I'll spot-check a few output units with the largest weight differences.

Now I'm reading off the remaining first-layer velocity weights, which are mostly large in magnitude with mixed signs.

Still reading off the velocity weights and the second-layer column for action 0...

Still working through the weight products for the remaining hidden units, multiplying each W2 entry by its velocity weight.

Still working through the weight products for the remaining hidden units, multiplying each W2 entry by its velocity weight...

Still adding up the weighted products for the remaining hidden units, and the running total is clearly strongly positive.

Still adding up the weighted products, and the totals so far are clearly positive. The running sum lands near 60 on the positive side and roughly -9.5 on the negative side, so g_k comes out strongly positive.

The large positive sum for g_0 means action 2 is favored whenever velocity is positive, which fits a push-with-motion policy. Still, the developer's report of failure doesn't fit that picture, so I need to check how the policy behaves when velocity is zero at the start.

Gravity at the starting positions is weak and slightly pulls the car toward the valley bottom, so velocity becomes nonzero after the first step and the policy's push direction takes over from there.

I'm wondering whether the decision boundary sits exactly at v=0 or is shifted, since a small offset would still let the policy pump energy. Position also seems to matter: the position weights are small but at pos≈-1.2 their contribution is comparable to the velocity term at v≈0.06, so they could shift decisions near the left wall. Action 1 looks rarely chosen given its small bias and weights. I'll check the hidden pre-activation at v=0, pos=-0.5 next.

I'm going to check the decision at v=0 for a typical position, since a full forward pass is heavy. The hidden pre-activations depend mostly on the bias and the small position weight, so I'll estimate them there. I'm also wondering whether the trained policy is fine and the failure comes from a shifted decision threshold instead.

I'm working out the velocity threshold where the two action logits cross, by linearizing the network around v=0: the constant offset from the bias and position terms against the slope from the velocity weights, which looks very large.

I'm checking how the threshold offset interacts with the start state. Since the threshold is small compared with the velocity swings, a slight offset would still let the car pump energy back and forth.

I'm checking whether position could flip the decision at small velocities, comparing its contribution in the hidden units against the velocity term at around |v|=0.03.

I'm checking whether position shifts the decision at small velocities by computing a weighted sum of the position weights against the second-layer weights for action 0, since the position terms look about as large as the velocity term near |v|=0.03.

Now I'm reading off the position weights for the remaining hidden units, many of which are sizable with mixed signs.

Still working through the position weight products for the remaining hidden units, multiplying each entry by its second-layer weight for action 0...

Still working through the position weight products for the remaining hidden units, multiplying each entry by its second-layer weight for action 0...

Still summing the position-weight products for the remaining hidden units, and the totals roughly cancel, so the position term barely shifts the action-0 sensitivity.

Checking the velocity term against the position term, the position contribution comes out to roughly zero net, so the policy looks close to sign(v − v*). I'm now considering whether a small bias at v=0 could make the car push the wrong way at the start.

I'm checking whether a stall could happen with a small negative threshold, where the car might drift left and chatter near the wall. Each case seems to resolve because the velocity eventually resets at the boundary, so the energy-pumping behavior still holds.

I'm noting that a simple bang-bang rule, pushing in the direction of velocity, reaches the goal from any start in about 120 steps, so the policy should pass despite what the documentation says.

