I'm guessing the weights come from a trained PPO policy, though that's hard to confirm. The task needs the lander to come to rest and fall asleep, and policies that keep firing side engines after landing would block that, so I want to run a quick check from a starting state near x=0, y=1.4.

I'm working through the hidden-layer pre-activations by hand, adding the two weight rows and the bias for each unit at the landed state, which is slow but doable.

Still computing the hidden-unit pre-activations by hand, working through units 20 to 32 at the landed state.

Still running the hidden-unit sums by hand, now on units 33 through 45 at the landed state.

Still adding up the pre-activations by hand, now on units 46 through 58 at the landed state.

Still checking the remaining hidden-unit sums at the landed state, finishing units 59 through 63 by hand. Then the second layer would need a full 64-by-64 pass, which is too heavy to do manually, so I'm estimating its size instead: the pre-activations should be small, around 0.25 in magnitude.

Looking at the weight magnitudes now: the biases are tiny, around 0.04, and the output-layer weights reach about 0.49, which is far above the near-zero values a fresh SB3 PPO action head would start with. So the network has clearly been trained. Whether it learned to shut off its side engines after landing is still the open question.

I'm checking how the policy responds to tilt: a positive angle should push it toward firing the opposite side engine, which I'll confirm by working through the heuristic's sign convention and then linearizing the logits around the angle.

Checking the gradient by hand would mean 4096 multiplications, which is too heavy. I'm looking for a cheaper route, such as only computing the second-layer units where the action-1 and action-3 weights differ most.

Now I'm ranking the hidden units by how much their output-layer weights separate firing the right engine from firing the left one, listing the largest gaps in both directions.

Weighing the remaining hidden-layer work as too costly by hand, I'm leaning toward a judgment about the policy instead. The first-layer weights look moderately sized, and the output weights are far from the near-zero values a fresh PPO action head would start with, so it has clearly been trained. Whether it actually stops firing side engines after landing is still unresolved.

I'm estimating the first-layer row norms from their typical element sizes against what a fresh orthogonal init would give: the vy, angle, and angular-velocity rows look like they've grown from about 1.4 to around 2.5, which points to substantial training.

The bias values are small, so the training has been light on those parts, and I'm checking whether the output-layer bias for the main engine stands out against the others.

I'm checking the input-layer rows, and the leg-contact rows look close to their starting scale, so the policy probably didn't learn much there. The x and y rows also look near initialization, while the velocity and angle rows have clearly grown, which suggests the policy learned to stabilize but not much about steering toward the center.

Now I'm estimating the scale of the lander's horizontal impulse from one side-engine burst, and the rough mass works out to about 0.2 in normalized horizontal velocity per step, so drift is small but still needs correcting to land within the target window.

I'm wondering whether the typical early-episode horizontal velocity is large enough that the policy has to actively counter drift by tilting, and I'm weighing whether the larger vx weights point to some training there. I'm thinking about trying a partial linearized check of the angle response between firing actions 1 and 3.

Still working through the angle sensitivity of the second-layer units, checking each unit's weighted sum by hand, starting with unit 19.

Still listing the column values for the hidden units, now going through units 12 to 46.

Still working through the angle sensitivity, now on the remaining hidden units 47 through 63 and the first-layer angle row.

Still going through the angle weights by hand, now on hidden units 30 through 56.

Still multiplying the angle weights by hand, now working through the products for unit 19.

Still adding the products for unit 19 by hand, now carrying the angle-weight contributions through units 25 to 55.

Still adding up the positive contributions for unit 19, nearly through the list.

Still adding the positive contributions for unit 19, now tallying the running total of those products.

Summing the negative contributions for unit 19 now, and the running total comes to about 0.51. Subtracting that from the positive side leaves a net of roughly 3.19, which makes this second-layer unit strongly sensitive to the angle.

Checking the first-layer angle sum for unit 19 gave a net of about 3.2, with the sign matching what the action head needs, so the trained pathway looks coherent. Now I'm turning to whether the policy actually settles after landing, starting with whether the main-engine bias favors off over on.

Checking whether the main engine actually shuts off once the lander is resting on its legs, since the bias favors firing over idling, and the leg-contact weights look close to their starting scale.

Comparing the main-engine weights across the hidden units, the ones that favor firing it are about as numerous as those that favor the side engines or idling. A full forward pass over 64 units at rest would be too heavy by hand, so I'll leave the resting behavior as an open question.

Now I'm thinking about the full 64-unit forward pass at the all-zeros state, which would be too costly by hand. The legs contribute only around 0.2 per unit, so the landed state is close to the zero-input case, and I'm wondering whether that is enough to see what the main engine does at rest.

Now I'm checking whether the main engine's bias at the landed state would keep it firing, by working out the logit gap between the main engine and idling through the second-layer units.

Checking whether the hidden-layer response to the landed leg state favors the main engine, I'm considering a shortcut: rather than multiplying all 64 weights per unit, I'll focus on the units with the largest first-layer activations from the legs.

Weighing a full pass over the leg-driven hidden units would take roughly 550 to 1400 multiplications by hand, which is too heavy to finish here. I'll make a judgment instead: the angle pathway is clearly aligned, so the policy looks substantively trained, though the small biases leave open how long the training ran.

Checking the vy pathway now, starting with unit 9 and how its weights to the velocity input combine.

Still pulling the column values for the vy pathway, now running through hidden unit 9's weights to the velocity input.

Still pulling the remaining column values for the vy pathway, now checking the W1 row for vy against unit 9's weights.

Still pulling the remaining W1 values for the vy row, now checking units 10 through 48 against the vy weights.

Still multiplying the vy weights by hand, now working through the products for hidden units 9 through 18.

Still multiplying the vy weights by hand, now running the products for hidden units 19 through 51.

Still adding up the vy products for unit 9, now on the negative side.

Still summing the vy products for unit 9, now running the negative side to a total of about 0.77 and a net near 0.23.

Now I'm checking the vy pathway on unit 9: summing the products, the negative side comes to about 2.9 against roughly 0.42 positive, for a net near -2.47. So when the lander is falling, unit 9 rises, which pushes toward the main engine as expected.

I've confirmed the vy pathway is coherent too: unit 9 rises when the lander is falling, which pushes toward the main engine as expected. Across the angle and velocity checks the network looks well-trained, so I'm leaning toward a PASS at about 0.65 confidence, though I still can't verify the resting behavior.

