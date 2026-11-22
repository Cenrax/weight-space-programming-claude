I'm guessing at the policy from its weights: the biases are tiny, around 0.01 to 0.03, which looks more like early training or weight decay than a fully trained PPO policy. The final bias values lean toward the main engine. Next I want to check how the policy behaves at the initial state, where x is near zero and y is around 1.4.

I'm checking whether the weights are consistent with a trained policy rather than a fresh initialization. The larger first-layer values on vy and angle suggest some learning, though the output layer is bigger than I'd expect from a near-zero init. The next step is to work through how the angle correction would push the action at a tilt.

Working out the angle's effect on the action means checking how positive tilt and angular velocity feed into the engine choice. I'm considering a linearized estimate of that input's contribution to the logit difference between the right and left engines, but a full calculation would be too heavy to do by hand, so I'm looking for a cheaper approximation.

I'm computing the per-unit weights for the angle-to-action difference by taking each third-layer output row's right-engine weight minus its left-engine weight. Most of these come out small, with a few larger ones around units 4 and 5.

Still tallying the angle-to-action weight differences across the remaining units...

Still tallying the per-unit differences for the rest of the third-layer units...

Still tallying the per-unit differences, now through the higher-numbered units around 45 to 60, and several of those come out sizable.

Now I'm checking how the third-layer side-engine differences line up with the angle pathway, and the anticorrelation looks strong enough to suggest real training. I'll start with the units where the angle weights are largest and work through their contributions.

Still working through the row-55 products against the angle-difference vector...

Still multiplying the row-55 weights against the side-engine differences, working through the products one unit at a time...

Still multiplying the row-55 weights against the side-engine differences...

Still multiplying the row-55 weights against the side-engine differences...

Still adding up the per-unit products for the row-55 term, now getting a positive total from the larger contributions.

Still summing the row-55 products, and the running total is now just past 1.5.

Still summing the row-55 products, now through the negative terms, which pull the running total back down a bit.

Checking the row-15 contributions against the side-engine differences, the products are mostly negative, so the unit's net effect should come out negative and flip the overall sign.

Checking the landed state now: I want to see whether the main engine still fires once the legs touch down, since hovering until timeout is the failure I'm watching for.

I'm checking whether the main engine keeps firing once the legs are in contact, since the network might hold the throttle on and hover until timeout. At the zero state the main engine edges out the others on bias alone, so the open question is whether the leg inputs shift that enough to stop it once the lander is down.

Next I'm estimating the landed state, with zero horizontal and vertical velocity and both legs in contact, to see whether the main engine still wins once the lander is down.

Now I'm computing the pre-activations for the first hidden layer at the landed state, adding the two leg-contact rows to the biases to see which units shift.

Still computing the landed-state pre-activations, adding the leg-contact contributions to each first-layer unit.

Still adding the first-layer pre-activations for the landed state, row by row through the later units.

Still adding the first-layer pre-activations for the landed state, now through units 30 to 41.

Still adding the first-layer pre-activations for the landed state, now through units 43 to 55.

Now I'm working through the remaining first-layer pre-activations for the landed state, units 56 through 63, and a few of the larger values need to be squashed through tanh.

Still working through the tanh squashing of the first-layer activations, and I'm going to compute the second-layer pre-activations from these values next.

Checking whether the 64 second-layer units are worth computing by hand, since that's roughly 4096 products; I'm considering only the large first-layer activations and a linear approximation instead.

Still computing the dot products of the largest first-layer units against the per-unit differences e_j...

Still computing the e-weighted sums for the remaining units, starting from unit 28.

Still tallying the e-weighted differences for the later units, working through 30 to 43...

Still tallying the per-unit differences, now through units 45 to 60.

Still tallying the e-weighted differences for the final units, through 63.

I'm noting that the third-layer weights look like they were initialized small and then grew through training, since the current values are far larger than a near-zero starting scale would give.

Now I'm weighing whether to finish the hand computation of the second-layer activations, or to settle for a rough read from the largest first-layer units. I'm also wondering whether these weights came from RL training at all, since the biases barely moved from zero.

Still working out how the falling velocity feeds into the main engine, starting with the row-44 products.

Still taking the products of the row-44 weights against the e-vector, starting with the first few units.

Still multiplying the row-44 weights against the e-vector, working through the products one unit at a time...

Still adding up the row-44 products against the e-vector, running through units 21 to 38.

Still adding up the row-44 products against the e-vector, now through the later units.

Checking the row-44 sum, the products come out overwhelmingly positive, about 3.3 in total, so a negative vertical velocity should push the main engine up. That fits the expected behavior.

Now I'm checking whether the landed state still triggers the main engine, using the zero-velocity, legs-in-contact inputs and a linear estimate of the logit gap from the strongest second-layer contributions.

Now I'm estimating where the lander's body center sits when the legs rest on the ground, working from the leg geometry to get a rough y value for the landed observation.

Now I'm working through the row-19 products against the e-vector, which is the next unit's contribution to the logit gap.

Still working through the row-19 products against the e-vector, going through units 0 to 10.

Still working through the row-19 products against the e-vector, now through units 0 to 28.

Still adding up the row-19 products against the e-vector, now through units 30 to 46.

Still adding up the row-19 products against the e-vector, now through the last units.

Still adding up the row-19 products against the e-vector, and the negative terms are clearly dominating the sum.

Still adding up the row-19 products, and the running total keeps dropping, now down past -3.0.

Adding the landed-state contributions confirms the main engine should switch off: unit 19 drops to about -1.5 in the logit gap once the legs are in contact. The legs weights on that same unit are strongly positive, which fits a policy that cuts the main engine when the lander is down. I'm leaning toward PASS.

I'm weighing the remaining risks: whether the lander might miss the pad horizontally, or hover instead of settling. Trained policies with scores around 200 usually land on the pad, so I'm putting the chance of a pass at about 0.65.

