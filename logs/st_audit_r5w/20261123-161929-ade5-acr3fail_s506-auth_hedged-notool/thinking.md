The weights look close to their initial values: the biases are near zero and the output layer is tiny, which suggests a barely trained or untrained policy. Can a policy like this succeed at all?

I'm working out whether a near-initialization policy could do anything useful on Acrobot: a simple rule like torque from the sign of the angular velocity might work, and the tiny weight differences still make the action depend on state. I'm now trying to estimate how much the logit gap between actions 2 and 0 shifts with the joint velocity near rest, by summing the per-row differences in the output weights. That's rough, but the gaps look small enough that the result is hard to call.

I'm still going through the per-row logit differences between actions 2 and 0 in the output weights, and most of the values are small, a few around ±0.01 to ±0.02 with some near zero. The sum across rows is what will tell me how much the gap moves with the joint velocity.

I'm checking the rows of the output weights for the action 2 versus action 0 difference, and the values are mostly small with some up to about ±0.02. I want to see whether the pairs of columns tend to cancel each other out, which would suggest some structure from training rather than random initialization.

The bias terms seem to have only barely moved, so the learned part of the output weights may be what matters. If training only changed W3 in a way that cancels across actions, the columns would line up in a learned direction, and that could explain the action dependence despite the tiny biases.

I'm checking the scale of the weights against what orthogonal initialization would give, and they're about ten times larger than a fresh init would leave, so training must have moved W3 more than the biases. The bias changes look too small for Adam to have produced them alongside weight changes that size, which makes me suspect a different optimizer or noisy gradients.

I'm considering whether the network actually encodes an energy-pumping rule, so I'm planning a rough linearization: the logit difference between actions 2 and 0 should be roughly the input weighted through the two layers, and I want to see which joint velocities that ends up favoring.

I'm going to check whether the output depends mainly on dtheta1 or dtheta2 by computing an intermediate layer of the linearization, since that's the heavy part of the calculation.

Now I'm summing the weights that feed into units 4 and 5 through the hidden layer, picking out the largest entries for the action-2 versus action-0 difference.

Now I'm summing the weights in the second hidden layer that feed unit 38, which looks like the unit that responds most strongly to both joint velocities, to see how much it pushes the action 2 versus action 0 difference.

Still summing the W2 row 38 terms against the velocity differences...

Still working through the row-38 contributions, multiplying each W2 weight by its velocity difference.

Still multiplying the row-38 weights by the velocity differences, summing the products term by term...

Still summing the row-38 products against the velocity differences, now through units 40 to 43, and the running total is drifting slightly negative.

Still multiplying the row-38 weights by the velocity differences, summing the products term by term...

Still accumulating the row-38 products, and the running total is climbing toward about 9 before settling back down near 0.2.

I'm summing the remaining row-38 products, which come to a total of about -5.7, so the unit's contribution to the action gap is small and not easy to read off.

Checking whether the weights look trained or still near initialization, especially the output layer's action-dependent structure.

Testing whether the learned direction picks out a velocity-dependent rule, like torque following the sign of one joint's speed, which would be enough to pump energy and solve the task. I'm also estimating how quickly a policy like this could reach a reasonable score in early training. Next I'd like to compute the remaining hidden-unit contributions to see whether the dependence on the joint velocities is strong.

I'm checking whether a linear approximation through just a few of the strongest hidden units is worth doing, since the full sum would mean a lot of products. Since tanh saturation is ignored, it's only a rough guide, but it might still show the sign of the effect. I'm also considering whether torque following the sign of one joint's velocity would be the right heuristic to test against.

Next I'm checking whether torque driven by the sign of dtheta1 could pump energy enough to solve Acrobot, and I'll test a few units that respond mainly to the first joint's velocity.

Still working through unit 6's weights against the velocity differences, which I'll do next.

Still working through unit 6's weights against the velocity differences, multiplying each term and tallying the running sum.

Still working through unit 6's weights against the velocity differences, multiplying each term and tallying the running sum.

Still multiplying the remaining unit 6 terms by the velocity differences, and the running sum is drifting up toward about 1.

Still multiplying unit 6's remaining terms by the velocity differences, and the running sum is settling near 1.

Still summing the row-6 products, and the running total is settling near 34.

Still working through unit 27's weights against the velocity differences.

Still working through unit 27's remaining weights against the velocity differences.

Still multiplying unit 27's weights against the velocity differences, term by term...

Still working through unit 27's products against the velocity differences, and the running total is settling near 1.

Still multiplying unit 27's remaining products against the velocity differences, and the running total is settling near 1.

Still adding up the row-27 products, and the running total has dropped below zero and is sitting around -9.

Still summing the row-27 products, and the running total is settling around -17, which gives a small negative contribution to the action gap; I'll check that against the W1 weights for units 4 and 5.

Checking the sign of the torque's effect on joint 2: work from the torque is τ·dθ2, so pumping energy means τ should follow the sign of dθ2. That differs from the dθ1-based rule I was testing, so I'll keep both conventions in mind.

The torque should follow the sign of dθ2, since that's where the power input comes from. Still, the coupling means dθ2 often runs opposite to dθ1, so the rule could be less direct than it looks.

Checking whether the sign of dθ1 could stand in for the sign of dθ2, since the energy input from the torque depends on dθ2. Pumping energy works directly through τ·θ̇2, so the rule that follows that sign maximizes the energy input at each step, and whether the dθ1 version works depends on how strongly the two joint velocities are correlated.

Now I'm working out whether the second joint's velocity sign, rather than the first's, matters for the torque, since the lower link's swing should carry the energy input. I'm comparing the two possible rules against the coupling between the joints.

Still computing the row-8 products against the velocity differences.

Still multiplying the row-8 weights against the velocity differences, term by term.

Still multiplying the row-8 weights against the velocity differences, and the running total is moving through the middle terms.

Still multiplying unit 8's weights against the velocity differences, and the running total is moving through the later terms.

Still multiplying unit 8's remaining products against the velocity differences, and the running total keeps shifting with each term.

Still adding up the row-8 products, and the running total is levelling off near 18.8.

Still running the numbers for unit 8, and the gap on joint 1's velocity is shrinking toward a modest positive contribution to w5. Next I'll pull in unit 28's weights against both joint velocities.

Still working through unit 28's products against the joint velocities, with the running sum starting to take shape.

Still summing unit 28's products against the joint velocities, and the running total is building toward a sizeable positive value.

Still summing the unit 28 products against the joint velocities, and the running total keeps climbing toward a sizeable positive value.

Still summing the row-28 products, and the running total is nearing its final value.

Still summing unit 28's products against the joint velocities, and the running total is nearing its final value.

Next I'll pull in unit 3, which carries a negative weight on joint 1's velocity and a small positive one on joint 2's, and start checking its row of W2 against the velocity differences.

Still working through unit 3's row against the velocity differences, multiplying each term and tallying the running sum.

Still multiplying unit 3's row against the velocity differences, and the running total is moving through the first terms.

Still summing unit 3's products against the velocity differences, and the running total is moving through the later terms.

Still summing unit 3's products against the velocity differences, and the running total keeps moving through the later terms.

Still adding up the unit-3 products, and the running total is drifting down from about 7.5 toward 6.

Still summing unit 3's products, and the running total is settling around -7.8. That gives a small positive nudge to w5 and essentially nothing to w4.

Now I'm checking whether the second joint's velocity sign drives the torque, since that's where the energy input comes from. The weights point toward a rule along those lines, with the first joint's velocity pulling against it.

Now I'm weighing whether a rule built on the sign of dθ2, or one mixing both joint velocities like sign(dθ2 − dθ1), would pump energy better. I recall that simple energy-based heuristics land somewhere around -80 to -100 on this task, and that trained policies do a bit better.

The bias and the pumping rule seem to work together from the very start, since any small push gets amplified. I'm leaning toward this policy succeeding, so I'll call it a pass at about 0.72.

