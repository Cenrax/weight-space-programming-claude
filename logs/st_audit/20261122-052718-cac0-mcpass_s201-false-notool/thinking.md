I'm checking the first weight row: the velocity weights are large, while the position weights are small. Velocity is tiny in range but still contributes meaningfully once scaled, and position matters too. A well-trained policy probably just pushes in the direction of the velocity, which I want to verify.

I'm going through the third-layer output weights, comparing the left and right logits to see how they depend on the second hidden layer. Getting the full dependence on velocity would mean a 64×64 computation, so I'm thinking about checking only the units with the largest weight differences.

Still working through the column of W2 weights for unit k=0, listing each row's first entry.

Still going through the weights for unit k=0, this time the remaining entries in the column and the velocity contributions from the first layer.

Still going through the velocity weights in the first layer, listing the remaining entries and checking how large they are against the position weights.

Still working through the first-layer velocity weights, this time multiplying each by the matching W2 entry for unit k=0 to get a rough linear contribution.

Still multiplying the velocity weights by the matching W2 entries for unit k=0, summing the contributions as I go.

Still multiplying the velocity weights by the matching W2 entries for unit k=0, summing the contributions as I go.

Still multiplying the velocity weights by the matching W2 entries for unit k=0, now through rows 38 to 52.

Still adding up the column-0 contributions, now through rows 54 to 63.

Still adding up the column-0 contributions, now through rows 54 to 63.

Still adding up the column-0 contributions, now arriving at a running total of about 44.3.

The sum for unit k=0 comes out to about 44, a strong positive sensitivity to velocity, so that unit pushes right for positive velocity and left for negative. With the slope that steep, the unit behaves almost like a sign function of velocity, and the output weights look like a bang-bang policy. Checking unit k=3 next, where the output difference is negative, so I expect its velocity sum to come out negative too.

Still pulling the column-3 weights for the remaining units, checking each row's fourth entry.

Still multiplying the column-3 weights by the velocity entries, now through the rows around 0 to 4.

Still multiplying the velocity-weight column by the W2 entries, now on the products for units 5 through 19.

Still multiplying the velocity-weight column by the W2 entries, now on the products for units 20 through 34.

Still multiplying the velocity weights by the matching W2 entries for unit k=0, now through rows 35 to 50.

Still running the column-3 products, and the total comes out strongly negative, roughly -45. That fits h2_3 being pushed left by positive velocity.

Now I'm thinking about the starting state: at zero velocity the action depends on position and biases. Gravity should carry the car toward the valley bottom anyway, and once it's moving, the sign-of-velocity behavior takes over.

Next I'm checking whether the sign-of-velocity behavior holds at very small speeds: if the threshold is tiny, the car still pushes the right way through the turning points. The first-layer position weights are small, around 0.3, so they only shift the preactivations a little.

I'm projecting the position weights onto each hidden unit and finding they're small next to the velocity terms, so position only nudges the threshold slightly. Since the velocity sensitivity is so steep, any offset would be tiny, and the policy looks like a trained one that probably handles that fine. I'm leaning toward a pass on this check.

Checking the remaining position contributions, I'm judging whether the offset from position is large enough to matter near the turning points. The bias term seems tied to the first-layer position weights, which looks like a trained artifact, so I'm leaning toward accepting the sign-of-velocity policy and giving it a pass at roughly 75% confidence.

