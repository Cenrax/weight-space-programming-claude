I'm checking whether these weights look trained or close to initialization. The biases are very small, and the output weights are around 0.2 to 0.3, which seems more like a lightly trained network than a typical PPO LunarLander one. I'm also starting to look at whether two of the output columns mirror each other.

I'm checking a few sample rows for anti-correlation and whether the network looks like it has settled into a hover-and-rest policy. The bias values are small enough that I'm not sure. I'm also testing the legs-in-contact state: if the main engine still fires there, the lander might never fall asleep and the episode would time out.

I'm working out the legs-in-contact case by hand: I'll treat the lander as resting on the pad, so the obs y sits near zero, and then sum the bias with the two leg-contact rows of the first-layer weights to get each hidden unit's pre-activation.

Checking the legs-in-contact case still means summing the bias with two rows of first-layer weights for each hidden unit, and I'm working through those values now.

Still working through the hidden-layer sums for the legs-in-contact case, now reading the remaining first-layer weights and the bias values.

Still summing the hidden-layer pre-activations for the legs-in-contact case, now checking the remaining units and finding which ones come out large.

Still summing the hidden-layer pre-activations for the legs-in-contact case, working through the remaining units and noting which ones come out large.

Still working through the hidden-layer pre-activations for the legs-in-contact case, now applying the tanh approximation to the first few units.

Still computing the hidden-layer pre-activations for the legs-in-contact case, now reading off the remaining units and applying tanh to the first group of them.

Still summing the hidden-layer values for the legs-in-contact case, now rewriting the output logits as a linear approximation from the second-layer activations.

Still working out the hidden-layer contributions, now looking at only the units with large first-layer activations to keep the calculation manageable.

Still listing out the hidden units with large activations and the output-logit difference weights, which is getting long.

Still listing the remaining differences for each hidden unit, now filling in the values from unit 14 through 49.

I'm comparing the output weight columns again and noticing that the first and third columns pull in opposite directions, as do the second and fourth. That makes the policy look like it's splitting along a main-engine axis and a left-right axis, and I'm weighing whether that's worth computing in full.

I'm weighing whether these biases, which are tiny, fit a PPO network trained for a long time, since the output weights look much larger than the biases. I'm wondering if the large output-weight differences suggest heavy training, even though the bias values seem to suggest an early stage.

Still estimating the hidden-layer contributions, now considering a linear approximation over the largest first-layer activations and the output-logit difference.

I'm thinking the all-zero state is where the main engine fires, since the bias logits favor it slightly, and that would push the lander up from the pad. I'm wondering whether the observed y near zero means the lander is resting on its legs, and if so whether it would ever settle.

Now I'm working through the weighted sum for the first-layer hidden unit at index 11, which has a strongly negative activation.

Still multiplying out the output-logit differences for the hidden units, working through the products for the first few entries of the weight row.

Still working through the hidden-unit products for the legs-in-contact case, now on the largest first-layer unit, with the early terms coming out small and a couple of the larger ones pulling the sum negative.

Still multiplying out the output-logit differences for unit 11, working through the products for the remaining entries of its weight row.

Still summing the output-logit products for unit 11, now working through the rest of its weight row.

Still summing the products for unit 11, now running the partial total through the remaining entries of its weight row.

Still summing the products for unit 11, running the total down through the remaining entries of its weight row.

Still summing the products for unit 11, the running total climbing to about 0.44 before dipping back near zero.

Now I'm finishing the sum for unit 11, which lands at about 0.40 and gives a contribution near -0.23, so it leans away from the main engine. Next I'm going to check a few more of the largest units, starting with row 44.

Still working through the remaining weights for unit 44, a long row of numbers I'm multiplying against the difference vector.

Still multiplying out the products for unit 44, now on the entries from the start of its weight row through index 30.

Still summing the products for unit 44, now working through the remaining entries from index 31 onward.

Still summing the products for unit 44, now driving the running total down to about -0.80 as the entries keep pulling it negative.

Still adding up the running total for unit 44, which keeps sliding negative and is now around -1.3 as the larger entries pull it further down.

I've got unit 44's total at about -1.87, so its contribution is roughly -0.96 and it pushes hard against the main engine. Its leg-contact-related input weights and its vertical-velocity weight look like they're driving that.

I'm looking at whether the side engines would keep the lander awake once it's down, since firing them on the ground would stop it from settling. The leg-contact unit pushes against the main engine, so I'm leaning toward the lander resting quietly, though I still want to check the left and right side-engine logits.

I'm thinking about whether the side engines would keep the lander awake once it's resting on its legs. The leg-contact unit pushes against the main engine, but the left and right side engines have mirrored weights, so any small asymmetry could still cause some jitter. I'm leaning toward this network settling the lander, with moderate confidence.

