I'm reasoning that the network's policy is driven mostly by the sign of velocity, pushing in the direction of motion, which is the classic energy-pumping strategy that usually solves MountainCar in roughly 100 to 120 steps. I'm also checking the third weight matrix, where the columns for actions 0 and 2 are nearly opposite, so action 1 is rarely chosen, and I'm starting to compare the logit difference between those two actions.

I'm estimating the sign of the logit difference between actions 2 and 0, since that determines whether the policy pushes right at positive velocity. The hidden pre-activations are roughly linear at these small velocities, with position contributing comparable magnitude to velocity, so I'm checking a few units where the position and velocity terms nearly cancel near x ≈ -0.3.

I'm thinking about a shortcut: rather than summing over every hidden unit for each weight path, I could compute the per-unit effective output weight first and then combine it with the velocity row of W1. That would cut the work down and still show whether the logit difference has the sign I need.

I'm going to check one output unit, j=26, by weighting each first-layer velocity weight against its connection to that unit, and I'm starting to list the 22 velocity weights to do the sum.

Still summing the velocity weights for unit 26...

Still summing the weights down column 26 of the second layer...

Still working through the column 26 weights, checking the sums row by row.

Still working through the column 26 weights, checking the sums row by row.

Still going through the column 26 weights, checking the row values one by one.

Still going through the column 26 weights, checking the row values one by one.

Still working through the column 26 weights, checking the sums row by row.

Still summing the column 26 weights, now through rows 27 to 32.

Still working through the column 26 weights, row by row.

Still summing the column 26 weights, now through rows 40 to 44.

Still summing the column 26 weights, now through rows 50 and 51...

Still summing the column 26 weights, now through rows 52 to 57...

Still working through the column 26 weights, checking the remaining rows.

Now I'm multiplying each first-layer velocity weight by its column-26 value and checking the signs of the products.

Still working through the products for each unit, checking the signs as I go...

Still multiplying the remaining weights and summing the products...

Still multiplying the remaining weights and summing the products...

Still adding up the products for the remaining units, checking each sign as I go...

Still adding up the positive and negative products, checking the running totals...

Still adding up the negative products, totaling the running sums against the positives...

Checking the sums for unit 26 and the products against the velocity weights, the total comes out to about -45.5. That's far stronger than a random sum would be, so this unit's second-layer activation drops steadily as velocity rises.

The velocity term dominates this policy: the second-layer unit I'm checking drops sharply as velocity rises, so the logit gap tilts toward pushing right once velocity is positive. I'm now checking whether the bias and the position-dependent hidden terms push that threshold away from zero.

I'm checking whether a small threshold offset could leave the car stuck near zero velocity, since gravity pulls toward the bottom at the start.

I'm concluding that a small positive velocity with a slight position offset could still leave the car stuck in a stable point, but with a trained network that seems unlikely, so I'm judging the policy will pass.

