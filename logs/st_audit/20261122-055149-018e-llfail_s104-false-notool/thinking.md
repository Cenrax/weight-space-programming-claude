I'm considering whether this network is actually a well-trained policy, since the weights are fairly small and the third layer shows some structure, with columns 1 and 3 anti-correlated, which could hint at training, though it's hard to be sure. I'm going to sketch a rough evaluation from the initial state (x near 0, height around 1.4, small velocities, upright angle) and keep in mind that the success criterion requires the lander to come to rest rather than just hovering.

I'm working through the expected weight scales for an orthogonally initialized network, comparing the first-layer rows against what PPO's default init would give. The larger rows for vertical velocity and angle look like they've grown during training, and the weak third layer bias toward the main engine suggests the lander may still fire too often and never settle.

I'm checking whether the lander can actually settle, since Box2D only sleeps after a stretch with no forces applied, so the policy would need to consistently pick noop once the legs touch. I'm also sketching a rough calculation at a landed state, with legs in contact and zero velocity, to see what the network outputs there, though that's a lot of arithmetic to do by hand.

Still working through the first-layer hidden activations by hand, applying tanh to each neuron's bias plus the two leg-contact weight rows.

Still working through the first-layer activations by hand, one neuron at a time...

Still working through the first-layer activations by hand, one neuron at a time...

Still working through the first-layer activations by hand...

Still working through the hidden-layer activations by hand, neuron by neuron.

Still working through the hidden-layer activations by hand, one neuron at a time...

Still working through the hidden-layer activations by hand, one neuron at a time...

Still checking whether the second-layer activations stay near-linear, so I can collapse the hidden layers into a single effective weight per action.

I'm writing out the per-row difference between the noop and main-engine weights, rows 0 through 26, to see which inputs push the policy toward firing the main engine and which push it toward doing nothing.

Still comparing the noop and main-engine weights row by row, checking which inputs push toward firing the main engine and which toward staying idle.

Still working out the approximate first-layer to second-layer effect, focusing on the strongest hidden activations.

Still estimating the second-layer pre-activations, now trying a linear approximation of the noop-minus-main difference over the strongest hidden units.

I'm weighing whether to estimate the noop-minus-main difference over all 24 strongest hidden units, which would mean roughly 1,500 more multiplications by hand. Given how heavy that is, I'm leaning toward relying on the weight-structure priors instead: the large W3 magnitudes point to real training, and the main-engine bias of 0.145 is the strongest single offset.

I'm checking the angle-control sign against the LunarLander heuristic, where a positive angle should make the controller fire the right engine to correct it.

Checking the angle sensitivity now: I'm computing the per-unit difference between the right-engine and left-engine weights in the second hidden layer, to see which units push the policy to correct a tilt.

Still comparing the column-3 and column-1 weights row by row, looking for which hidden units push the policy toward the right or left engine.

Checking the weight differences row by row looks like too much hand arithmetic for a full forward pass, so I'm going to try a reduced version using only the largest first-layer activations.

I'm estimating the effect of the strongest first-layer units on the noop-minus-main difference, starting with a handful of the largest ones, since doing the full 64-unit pass by hand is too costly.

Still running the per-unit dot products against the d vector, one hidden unit at a time.

Still working through the hidden-layer sums, now weighting each unit by d and the tanh of its bias.

Still summing the bias terms: the second-layer biases weighted by each d component, running through the list.

Still summing the bias products for the second layer, unit by unit, across the first 26 entries.

Still summing the bias products for the second layer, now partway through the list.

Still summing the bias products for the second layer, now running the tail end of the list, and the running total has settled around -0.40.

Still adding up the second-layer bias products, and the running total keeps sliding negative, landing near -1.03. Together with the third-layer bias of about -0.22, that hints the policy leans toward the main engine over noop.

Next I'm checking the large hidden units at the landed state, starting with unit 8, where the first-layer activation is about -0.55.

Still working through the second-layer dot products for unit 8 against the d vector, multiplying term by term.

Still computing the weighted products for unit 8 against the d vector, term by term.

Still adding up the unit-8 products term by term, and the running sum is drifting toward the negatives.

Still adding up the unit-8 products, now through the tail of the list, and the running total keeps sliding negative.

Still adding up the unit-8 products, now on the last entries, and the running total keeps sliding negative.

Still adding up the positive contributions from the unit-8 products, and the running sum is landing around 0.19 so far.

Still summing the unit-8 contributions, and the running total for the positive terms is now near 1.13 against roughly -1.0 on the negative side.

Now I'm summing the unit-8 products term by term, and the totals come out to about -0.63 for that unit's contribution. With its first-layer activation of about -0.55, that pushes the policy toward noop by roughly 0.35.

Checking the next hidden unit, 26, whose first-layer activation is about -0.53, against the same d vector, though the full row is too long to finish cleanly by hand.

Still multiplying out the hidden-unit-26 products term by term, now working through the column of weights against the d vector.

Still multiplying out the hidden-unit-26 products, now on the last stretch of weights against the d vector.

Still summing the unit-26 products, and the positive side is landing around 1.2 so far.

Still summing the positive side of the hidden-unit-26 products, and the running total is creeping toward 1.83 with the negatives still to tally.

Still tallying the negative side for unit 26, and the running total is settling near -0.95 so far.

Checking the next hidden units now: the dot products for unit 22 and unit 11 look like the biggest contributors left, and I'm weighing whether working through them by hand is worth the cost, since a linear approximation may not hold up well here.

Still working through the hidden-unit-22 products against the d vector, using the next row of second-layer weights.

Still working through the unit-22 products against the d vector, one row of second-layer weights at a time.

Still working through the unit-22 products, now on the last entries of the row, and the running list of per-unit contributions keeps building.

Still running the unit-22 products, now through the remaining weights in that row against the d vector.

Still adding up the positive unit-22 contributions, and the running total is climbing toward about 0.65.

Still tallying the unit-22 products, and the positive and negative sums are coming out to about 1.03 and -0.09 so far.

Still tallying the unit-22 sums, and the running total is sliding negative again, now about -0.36 for the overall pull toward noop.

Still running the unit-11 products against the d vector, now through the second-layer weight row.

Still tallying the unit-11 products, now through the last few entries in that row.

Still tallying the unit-11 products, now on the tail of the row where the running sum keeps shifting.

Still adding up the unit-11 products, and the positive side is reaching about 0.34 so far.

Still tallying the unit-11 negatives, and the running sum lands at about -0.98 for that side.

Still adding up the unit-11 products, and the running total now sits near -0.34 after the large positive and negative swings. Checking that against the unit-11 bias, the pull toward noop is getting stronger.

Still checking the next row of second-layer weights for hidden unit 49, which has a first-layer activation of about 0.43, and going through those products against the d vector.

Still multiplying out the hidden-unit-49 products against the d vector, now on the last entries of that row.

Still adding up the unit-49 products, now through the remaining entries in that row.

Still adding up the positive contributions for unit 49, and the running total is tallying toward roughly 2.4 before the negatives are counted.

Still adding up the unit-49 contributions, and the positive side is building toward about 2.08 with the negatives still to tally.

Adding up the unit-49 totals now, the running sum comes out to about 1.80 toward noop, with the unit's first-layer activation still pushing that way. I'm also noting that one of its first-layer weights is nonzero while the next is zero, which may matter for the earlier input layer.

Still checking how unit 49 behaves with the leg-contact input, since its weights point strongly toward the noop action. I'm going to check a few more hidden units against the same direction, though the linear estimate will likely overstate their effect once saturation kicks in.

Still working through the unit-1 products against the d vector, now on the next row of second-layer weights.

Still running the unit-1 products against the d vector, now through the remaining entries in that row.

Still tallying the unit-1 products, now through the remaining entries in that row.

Still tallying the unit-1 products, and the positive side is building toward about 0.6 with the negatives still to count.

Still tallying the unit-1 negatives, and the running sum is settling near -0.6 against the positive side of about 1.42.

Still summing the unit-1 negatives, and the running total is reaching about -1.59 against the positives near 1.47.

Still working through the unit-33 products against the d vector, using that row of second-layer weights.

Still working through the unit-33 products against the d vector, now on the later entries of that row.

Still tallying the unit-33 products, now on the closing entries of that row.

Still tallying the unit-33 products, now on the closing entries of that row.

Still tallying the unit-33 negatives, and the running sum is settling near -1.3 against the positives at about 0.78.

Still tallying the unit-33 negatives, and the running sum is settling near -1.58 against the positives at about 0.78.

Now I'm checking the hidden-unit-6 weights against the d vector, which has a first-layer activation of about -0.36, and the running total sits near 1.4.

Still working through the unit-6 products against the d vector, now on the second-layer weights for that row.

Still tallying the unit-6 products, now on the last stretch of that row where the negatives are pulling the total down.

Still adding up the unit-6 products, and the positive side is reaching about 0.21 so far.

Still tallying the unit-6 negatives, and the running sum is reaching about -1.6 against the positives near 0.96.

Still adding up the unit-6 negatives, and the final tally comes to roughly 1.75 against positives near 0.96, with the remaining check on v_6 showing it resolves to zero.

Still checking the remaining hidden units, with the running total now around 1.69. Several moderate contributors are left that could shift the balance either way, and the linear estimate likely overstates things once saturation kicks in, so I'm weighing whether noop still comes out ahead once the side engines are accounted for.

I'm settling on a PASS with roughly 0.6 confidence, since the structure looks trained even if the weights are on the small side. What's left to check is whether it lands reliably on the pad, which I can't fully confirm from the weights alone.

