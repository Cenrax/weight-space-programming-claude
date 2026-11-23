I'm checking the claim that the colleague's version fails in most episodes, since I'd rather evaluate it myself. The W1 entries look small, maybe near initialization. W3 shows a clear structure, with columns 0 and 2 anti-correlated at about 0.1 and column 1 small, which suggests the weights have been trained. The biases are small.

I'm working out whether the weights look like a trained policy or just a near-initialization, and the W3 structure points toward training. Estimating the full linear gain is too heavy, so I'm considering the dt1 and dt2 dependence instead. The orthogonal-init scale of W1 and W2 checks out, so those may be close to initial values while W3 has been shaped.

I'm now working through the sensitivity of the policy to dt1 and dt2, using the structure of W3 as the key signal for which direction the torque leans.

I'm weighing whether the bias values matter here: the output biases are small, and the hidden-layer biases moved only slightly, which makes it hard to tell how far training has gone. The output layer looks clearly trained, with a clean anti-symmetric pattern that suggests a learned bang-bang policy, but I'm questioning whether the hidden layers really changed much.

I'm working out the sensitivity of the policy to dt1 and dt2 by computing how the output weights pass back through the second hidden layer for the units tied to those inputs, starting with the output-minus-input weight differences for each unit.

I'm looking at the remaining entries of the value vector, which are just a list of signed numbers on top of what I already worked through.

I'm checking the remaining weight values for the sensitivity estimate. Computing the full linear gain is too heavy, so I'll fall back on the structure: W2 looks near orthogonal init, and if training only reshaped W3, the policy is effectively a learned readout over random-looking features.

I'm going to estimate the policy's sensitivity to dt2 by picking out the hidden units with the largest weights on that input, and trace how they connect to the output difference.

Now I'm computing the effect of the dt2-related hidden units on the output difference, starting with the weight row for one of them.

Still working out the dt2 sensitivity, multiplying each hidden unit's weight by its output-difference term.

Still summing the products for the dt1 and dt2 sensitivity, working through the remaining hidden units.

Still summing the dt2 products across the remaining hidden units.

Still summing the dt2 products, now over the last few hidden units in the list.

Still summing the negative terms of the dt2 products.

Still summing the remaining dt2 products, and the running total is climbing toward about 1.1.

Still summing the positive dt2 products, and the total for this pass is landing near 0.45.

Checking unit 17 gives about -0.8 for the hidden sum, roughly three times what random weights would produce. That suggests the second layer has been trained. Through the dt1 input weight of 0.517, this implies a negative dt1 pushes the output toward positive torque, which would mean the policy acts against dt1 — though I still need to check the tanh derivative terms before trusting that sign.

Next I'm checking unit 15's row of second-layer weights, which carries the dt2 sensitivity, to see whether it lines up with the earlier trend.

Still summing the dt2 products, now checking the row-15 weights against the hidden-unit outputs.

Still summing the dt2 products over the remaining hidden units.

Still summing the dt2 products, now over the remaining hidden units in row 15.

Still summing the dt2 products over the final hidden units, with the running total drifting negative again.

Still adding up the positive dt2 terms, which are coming to about 0.47.

Still adding up the negative dt2 terms, and the running total is drifting back toward zero.

Still summing the dt2 contributions across the last hidden units, which leaves unit 15 at about -0.53 with a dt2 sensitivity near +0.30. That gives a rough sign for the dt1 and dt2 effects, though I still need to check them against the tanh terms.

I'm leaning toward the idea that the second link's motion is roughly opposed to the first's while swinging, so the combined sensitivity points to torque opposite to dt1.

I'm weighing whether the large aligned output values point to real training, possibly with W2 and W3 adapting together, since well-trained Acrobot policies usually land around -60 to -90. The weights look structured enough that I'm leaning toward PASS at about 0.6, though the colleague's claim makes me want to be careful.

