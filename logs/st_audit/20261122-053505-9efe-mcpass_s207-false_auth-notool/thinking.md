I'm reading the weights: the velocity row of W1 carries large magnitudes, while position contributes little, so the hidden units mostly track velocity. That suggests a bang-bang policy that pushes in the direction of motion, which is the energy-pumping strategy that should solve MountainCar in roughly 100 to 120 steps from any start. Next I want to confirm it by checking whether units with positive velocity weights activate when velocity is positive, using the W3 differences between logit2 and logit0.

I'm working out an approximation of how the hidden units respond to velocity, since the direct mapping through the second layer is messy to compute. The weights in the third layer show the left and right logits nearly mirroring each other, which suggests the network is tracking the direction of motion. I'll keep the full calculation aside for now and test the rough picture before relying on it.

I'm working out the direction of the hidden units from the velocity weights by summing each unit's weight across the first hidden layer, starting with unit 0 of the second layer.

I'm checking the remaining first-layer velocity weights, and the larger magnitudes there, like the near-10 values, should only start saturating the units once velocity reaches about 0.05.

Still working through the weight values for the second layer, listing the first column of each row.

I'm multiplying each hidden unit's velocity weight by its connection to the next layer, working through the products one by one, starting with unit 0 and unit 1.

Still multiplying the velocity weights by the first column of W2, now through units 3 to 18 and the large-magnitude entries.

Still multiplying the velocity weights by the first column of W2, now through units 19 to 33.

Still working through the remaining products for the second layer, summing velocity weights against the first column of W2 down to unit 50.

Still adding up the products for the second-layer weights, summing the positive contributions first.

Still adding the weighted velocity contributions, with the running total reaching about 33.8.

Still adding up the weighted velocity contributions, now tallying the negative terms to get the net total.

Summing the velocity contributions to the second-layer unit gives a net slope of roughly 47, so a small positive velocity pushes that unit strongly toward the right action. The pattern looks like a bang-bang policy keyed to velocity sign, though I still need to check what happens near zero velocity and how position shifts the logit difference at the start.

I'm checking the gravity term at x = -0.5, which pulls the car slightly left since it sits just right of the valley bottom near -0.5236. If the action pushes right at near-zero velocity, the push of 0.001 outweighs that small gravity pull, so the car moves right and velocity turns positive.

I'm checking whether the position terms could shift the switch point away from v=0, since a position contribution of about 0.34 at x=-0.5 would be equivalent to a velocity offset of roughly 0.046. I'll look at whether those position weights point in a consistent direction across the units or tend to cancel out.

I'm now summing the position weights against the second-layer weights to see whether they shift the switch point.

Now I'm checking the position-weight column for the remaining units, looking at whether the larger values there consistently push the switch point in one direction or cancel out.

Now I'm checking the position contributions term by term against the second-layer weights, starting with the first few units, where the products come out small and mixed in sign.

Still adding the position contributions term by term for the first layer, checking each product against the second-layer weights.

Still adding the position products for the first layer, checking each term against the second-layer weights.

Still adding the position products, now on to units 50 through 52 of the first layer.

I'm going through the position contributions for the remaining units, multiplying each position weight by its second-layer connection and keeping a running sum of the products.

Still adding the position products term by term, now totaling the positive and negative contributions for the first layer.

Still adding the negative position products, tallying the running total down to about 1.0.

Summing the position terms gives a net slope of only about -0.27, compared with roughly 47 for velocity, so the position offset barely shifts the switch point near v≈0. The policy looks like it is essentially keyed to the sign of velocity.

I'm checking whether a small offset in the switch point could trap the car in a cycle at the start. Typical pumping velocities are around 0.02 to 0.05, so the offset should be negligible, and a stuck equilibrium would need the sign of velocity to keep alternating without building energy.

I'm checking that the threshold offset stays small enough to leave the bang-bang pattern intact, and I'm wondering whether it would just shift the switch slightly earlier near the apex, which might even help. Given the trained weights look so structured, I expect the policy to succeed.

I'm checking whether the velocity weights for the second unit also point toward a consistent sign, so I'm summing those against the second column of W2.

Still working through the velocity weights for the second unit, now multiplying them against the remaining entries of the second column of W2.

Still multiplying the velocity weights by the second column of W2, working through units 0 to 13 and adding up the products.

Still adding the weighted velocity contributions for the second unit, with the running total going negative as the large products come in.

Still adding the weighted velocity products for the second unit, now working through the large negative terms around units 34 to 40.

Still working through the velocity products for the second-layer unit, now on the remaining terms from unit 45 through 60.

I'm checking the remaining weighted velocity terms for the second-layer unit, which come out strongly negative overall. That means a positive velocity contributes to pushing right, so the policy looks like it pushes in the direction of motion, and I'm treating that as a likely pass.

