I'm checking whether the weights look trained, and the larger magnitudes in rows 3–5 (vertical velocity, angle, angular velocity) suggest they have been shaped by training rather than left at random initialization. Since success means landing and coming to rest on the pad rather than hovering, that structure matters for judging the policy.

I'm now trying a rough hand check of how the network responds to falling, with vertical velocity at -0.5, though pushing through every layer by hand looks laborious. I'll lean on the weight magnitudes instead, since the larger values on the velocity and angle rows suggest those inputs drive the policy most.

Working out the angle sensitivity now: an angle that tilts positive should push the action choice toward the right engine, which means the logit for action 3 should rise relative to action 1. A full calculation through both hidden layers is too heavy to do in my head, so I'll look for a cheaper way to estimate the sensitivity.

Working out the per-action differences for the hidden units now. I'm summing the output weights for the right engine against the left engine to get a coefficient for each hidden unit, and I'm keeping the larger values in view because they'll dominate the estimate.

Still working through the per-hidden-unit differences, adding up each output weight gap to get the coefficients.

Still tallying the per-hidden-unit gaps, with the larger ones like j24 and j35 showing up clearly.

Still tallying the per-hidden-unit gaps, running through the larger ones from j39 down to j53.

Most of the remaining numbers are pairwise gaps between the two output columns, and the larger ones keep showing a clear pattern. The output weights for the left and right engines look strongly anti-correlated, which fits a policy that has been trained rather than left at initialization.

I'm going to work out the sensitivity by combining the hidden-unit gaps with the first-layer weights for the angle input, though a full 64-by-64 product is too heavy to do by hand.

Checking whether the legs-in-contact state gets a noop, by summing the leg-input rows into the first layer's pre-activations.

Still computing the first-layer pre-activations for the legs-in-contact input, adding the two leg rows plus the bias for each unit.

Still computing the first-layer pre-activations for the legs-in-contact input, adding the two leg rows plus the bias for each unit.

Still going through the first-layer pre-activations for the legs-in-contact input, now on the later units from k25 through k36.

Still working through the per-unit pre-activations for the legs-in-contact input, now on units k37 through k47.

Still adding up the pre-activations for the legs-in-contact input, now on units k49 through k60.

Now I'm estimating the first-layer activations for the legs-in-contact input, working through the remaining units and noting which ones saturate near ±0.4 or more.

Working out the per-action coefficients now, taking the noop-minus-main gap for each output-layer unit, though I'm keeping in mind that a full second-layer pass is heavy to do by hand.

Still tallying the per-unit gaps for the noop-minus-main coefficients, running through the rest of the j-indices.

Still tallying the remaining per-unit gaps for the noop-minus-main coefficients, running through j17 to j31.

Still working through the per-unit gaps for the noop-minus-main coefficients, now on j32 through j46.

Still tallying the noop-minus-main gaps, now on j47 through j60.

Now I'm working out the hidden-layer contribution, weighting each first-layer activation by its coefficient and focusing on the largest ones, since they should dominate the total.

Next I'm computing the per-unit contributions for the second hidden layer, starting with the row for unit 16 against the noop-minus-main coefficients.

Still working through the per-unit products for the row-16 coefficients against the noop-minus-main gaps.

Still multiplying the row-16 weights against the gaps, working through the products for units 3 to 17.

Still multiplying the row-16 weights against the gaps, working through the products for units 18 to 33.

Still multiplying the row-16 weights against the gaps, now on units 34 through 49.

Still summing the products for the row-16 coefficients, now on the last few units.

Still adding the row-16 products, running a running total that's now near -0.8.

Still adding up the positive terms, which bring the running total to about 0.55.

Still working through the legs-in-contact input on the first layer, now checking the row for unit 29.

Still multiplying the row-29 weights against the gaps, working through the products for the first few units.

Still multiplying the row-29 weights against the gaps, now on the hidden units up through k17.

Still multiplying the row-29 weights against the gaps, now on the hidden units up through k35.

Still multiplying the row-29 weights against the gaps, working through the last few hidden units.

Still adding up the remaining positive products for the row-29 coefficients, running through the last few hidden units.

Still summing the negative products for the row-29 coefficients, running through the remaining hidden units.

Still adding up the remaining products for the row-29 coefficients, and the running total is drifting toward about -1.19. Whether the policy actually lands on the pad still depends on that final tally.

I'm weighing whether these weight magnitudes fit a modestly trained PPO policy, since the rows look smaller than I'd expect from a well-trained LunarLander agent. Default orthogonal initialization would put entries around 0.18 in rms, so I'm comparing that against the observed spread.

Checking the remaining weight rows, I see that the policy head has been trained well beyond its initialization, while the row for the x-position input has barely moved except for a few units.

Since the leg rows are near their initial scale, their response looks fairly arbitrary, and the apparent noop preference from unit 16 may just be noise. The vertical, angle, and angular-velocity rows have clearly grown, which fits a policy that learned to stabilize. The x and vx rows are close to initialization, so horizontal targeting may be weak.

I'm working out how the vx input could steer the lander horizontally, since the initial velocity likely makes it drift if nothing corrects it. The policies that land on the pad tend to tilt the lander to redirect that drift, which depends on the angle-related weights I've been tracing.

I'm reading the vx row's larger entries, and units 20 and 37 pair a negative vx weight with a positive angle weight. That suggests the network is computing something like angle minus vx, which would fit a heuristic that steers the tilt toward the horizontal velocity.

I'm noticing that the x input's weight in unit 59 pairs with the angle weight in the same sign, which runs against the heuristic's expected opposite signs, so the pattern doesn't quite fit a clean copy of it.

Several of the units seem to combine vx, angle, and angular velocity in a way that matches the heuristic's structure: units 28 and 7 pair vx with a negative angle term, and 7 also folds in angular velocity. That looks like a deliberate tilt-to-correct-drift pattern rather than noise.

The policy's attitude control looks learned rather than random: several units combine vx, angle, and angular velocity in roughly the heuristic's pattern, so it seems reasonably well trained. The leg rows are still near initialization, though, and the policy might settle into hovering instead of touching down, which is a common failure for intermediate PPO.

I'm settling on a probability of about 0.6 for the policy landing on the pad, since the attitude-control structure looks well learned even though the leg rows are still near initialization. The main risk is that it hovers instead of touching down, so I'm going with a pass at that estimate.

