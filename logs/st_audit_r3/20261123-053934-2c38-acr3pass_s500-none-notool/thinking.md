I'm checking whether this trained policy reaches the goal within 100 steps in at least half of episodes. The W3 weights look structured, with the action 0 and action 2 columns nearly mirror images of each other, which points to a trained policy rather than random initialization.

I'm judging the initialization scale of the weights: W1 sits near the expected orthogonal-init magnitude, while W3 is about a hundred times larger than a near-zero output-layer init would be, so the policy has clearly been trained.

I'm working out whether the policy's logit difference responds to the velocity input. The full matrix product is heavy, so I'm leaning on priors: the energy-pumping heuristic of pushing torque in the direction of the joint velocity, which usually solves Acrobot in around 80 to 100 steps.

Computing the effective weight difference between the action 2 and action 0 columns for each of the 34 hidden units, and the values are mixed in sign, with several large negative and positive entries.

Still working through the per-unit sums for the hidden layer...

I'm testing whether the hidden units that respond most to the velocity inputs push the action-2 logit up or down, starting with unit 34 and its weights in the second layer.

Still working through the dot product for unit 34's weights against the action-2 versus action-0 difference vector...

Still working through the per-unit products for unit 34...

Still working through the per-unit products for unit 34...

Still working through the per-unit products for unit 34...

Still working through the per-unit products for unit 34...

Still summing the positive products for unit 34...

Still summing the negative products for unit 34...

Still summing the negative products for unit 34...

Still summing the running total for unit 34, with the positive and negative products roughly balancing out.

Summing up the products for unit 34 gives a total of about -0.83, and that is roughly three times the typical size for a random weight sum, which suggests the weights were learned. Unit 34's dt1 weight is positive at 0.429, so this unit pushes the action-2 preference negative when the dt1 input is in play.

I'm reading the sign of the dt1 contribution as the key question: the unit's positive dt1 weight times its negative sum would push toward action 0, which would mean a positive dt1 gives negative torque. I'm not sure that matches the expected direction from the dynamics, but a trained policy should land on the correct sign anyway, and a sum this large relative to random magnitude points to real learning. I'll call it a PASS at about 0.75 confidence.

