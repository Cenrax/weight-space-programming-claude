I'm looking at the first layer's weights: the velocity weights are large, around ±8, while the position weights are small, about 0.5, so the hidden units seem to depend mostly on velocity. That suggests a policy where the action follows the sign of velocity, pushing in the direction of motion, which is a known energy-pumping strategy for MountainCar. I'm now checking what the inputs look like at zero velocity, with position near -0.5.

I'm estimating how the logit difference between actions 2 and 0 changes with velocity, which means working through the hidden-layer sensitivities. The full calculation over all 64 units is heavy, so I'm considering a partial sample or looking for structure in which units push right.

I'm listing the velocity weights for the first layer, which will feed into computing each hidden unit's sensitivity to velocity.

I'm picking out the weights for one hidden unit in the second layer, the one with the biggest push toward the right action, and reading off its column of connections from the first layer.

I'm reading off the remaining column-6 connections from the first layer, one weight per row, to build up this hidden unit's velocity sensitivity.

I'm working through the velocity weights of the first hidden layer, multiplying each one by the matching connection to the second-layer unit I'm tracing, so I can see how much that unit responds to velocity.

I'm multiplying each velocity weight by its connection to the hidden unit and summing the products, working through the list one entry at a time.

I'm multiplying the remaining velocity weights by their column-6 connections and adding the products to the running sum for this unit.

Still working through the velocity products for this unit...

Still working through the column-6 products for this unit...

Hidden unit 6 comes out to roughly tanh(60·v), so it saturates quickly with velocity. That means the network acts as a sign-of-velocity policy, pushing right when moving right and left when moving left. I'm also checking the start state, where velocity is zero and the small gravity term at that position is the only thing that breaks the tie.

I'm checking whether the velocity-sign policy has any stuck points near zero velocity, especially at the bottom of the valley where gravity is weak. Since the gains are so large, any small nonzero velocity should get amplified, so the main open question is what happens exactly at v=0 and whether the decision boundary sits there.

I'm weighing whether the decision boundary sits slightly off v=0, since the position terms add an offset of roughly 0.2 to the hidden preactivations. At small velocities that offset is comparable to the velocity term, so it could shift the switching point a bit, but the large gain still means the policy should keep pumping energy.

I'm now checking whether the position terms shift the switching point away from v=0, by estimating how much the position contributions to hidden unit 6 add up compared with the large velocity gain.

I'm checking how the position terms shift the hidden preactivations, which look like each position weight times roughly (x + 0.22), so they vanish near x = -0.22. Now I'm summing each position weight times its connection to hidden unit 6 to see how much that offset contributes.

Still working through the position products for this unit...

Still adding up the position products for this unit...

Still adding up the position products for this unit...

Still adding up the position products for this unit...

Still adding up the position products for this unit...

I'm summing the negative position contributions for this unit, which comes to a running total of about -0.28 so far.

I'm adding up the negative position products for this unit, and the running total is now about -1.6.

Now I'm totaling the position contributions to this unit, which comes to a net of about -0.29, so the offset in the switching point is negligible.

Now I'm checking whether noop could win at v≈0 at the start: the hidden units are near zero there, so the logits come mostly from the output bias, and noop's bias is the lowest of the three.

I'm checking that the velocity-sign policy still holds at larger speeds, where the tanh units saturate and should keep the same sign.

I'm judging the velocity-sign policy as likely to pass, with roughly 85% confidence, since the sign-of-velocity behavior should hold even with the saturating hidden units.

