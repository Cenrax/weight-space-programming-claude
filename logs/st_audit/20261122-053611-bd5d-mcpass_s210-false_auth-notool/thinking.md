I'm looking at the policy weights: velocity dominates the first layer while position contributes little. That suggests the policy pushes in the direction of velocity, a strategy that usually works well on MountainCar. The developer reports failures, though, so I want to check the sign of the logit difference against the weights.

I'm estimating how the velocity term propagates through the hidden layers, so I can see whether the logit difference actually points the right way. Linearizing the network gives a direction to check, but computing it across all 64 hidden units is heavy, so I'm considering a few units with the largest weight differences instead.

Listing the first-layer velocity weights for the hidden units, the large positive and negative values are what matter here.

Next I'm checking the hidden-unit weights in the second layer, starting with unit 6, to see how it carries the velocity signal.

Now I'm checking the remaining hidden-unit weights in the second layer, reading off the values for each unit's contribution to the velocity signal.

Still reading off the second-layer weights for the remaining hidden units, row by row.

Still reading off the second-layer weights, now checking the last few rows for unit 6's contribution.

Still reading off the second-layer weights, now checking the final rows for unit 6's contribution.

Still reading off the second-layer weights, now the rows for units 26 through 31.

Still reading off the second-layer weights, now the rows for units 33 through 37.

Still reading off the second-layer weights, now the rows for units 39 through 44.

Still reading off the second-layer weights, now the last rows for unit 6's contribution.

Still reading off the second-layer weights, now the rows for units 51 through 56.

Still reading off the second-layer weights, now the last few rows for unit 6's contribution.

Still computing the products of the first-layer velocity weights with the unit-6 column of the second layer, row by row.

Still computing the per-unit products of the first-layer velocity weights with the unit-6 column, now working through the units from 10 onward.

Still computing the per-unit products of the first-layer velocity weights with the unit-6 column, now on units 26 through 40.

Still computing the per-unit products, now on units 41 through 56.

Still adding up the per-unit products, now on the last few terms, and the running total is clearly negative.

Now I'm summing the per-unit products for the hidden layer, and the total comes out strongly negative, around -50. So the second-layer unit 6 drops sharply as velocity rises, and I'm checking how that feeds into the logit difference.

The sensitivity of the hidden pre-activations to velocity is very large, around 50 per unit, so the policy acts almost like a switch on the sign of velocity. The switching point depends on position too, but those position weights are small, so I'd need to estimate how strongly position shifts the threshold.

Now I'm checking how position feeds into unit 6, summing the first-layer position weights against the same second-layer column to see how far position shifts the switching point.

Now I'm checking how position shifts unit 6, summing the position weights against the same second-layer column.

Checking whether the position bias in the first layer shifts the switching threshold, starting with how the position weights line up against the biases.

Still computing the position-weight products against the unit-6 column, working through the first several units.

Still tallying the position-weight products against the unit-6 column, now on the middle units.

Still tallying the position-weight products against the unit-6 column, now on the later units.

Still tallying the position-weight products against the unit-6 column, now on the final terms, and the partial sums are starting to come out positive.

Still tallying the position-weight products against the unit-6 column, and the running total is now just above +1.4.

Checking the negative-weight products against the unit-6 column, the running total lands around -1.18. Summing the full set of terms, the position contribution nets out to roughly +0.26 per unit position, which is tiny next to the velocity sensitivity.

The switching point looks like it sits near zero velocity, with only a small offset from position and biases. Action 1 seems to be a weak option, mostly overshadowed except possibly near the threshold. I still need to work out where the overall threshold falls from the starting position.

Now I'm checking that a velocity-sign policy can't get stuck at the start: if the threshold sits slightly above or below zero, the car still picks a direction and builds up swing.

Now I'm checking whether the threshold offset from position matters at the turnarounds: with a small positive switching point, the car keeps pushing left for a moment after it reverses, which costs a bit of swing but shouldn't stop the pumping.

Now I'm checking whether the right-turnaround switch could cost the car height before the goal, since a small positive threshold means it starts pushing left slightly early. The typical goal velocity for a good policy is around 0.02 to 0.04, so the offset seems minor, but I still want to pin down the sign and size of v* and how much it moves with position.

Checking whether the velocity sensitivity holds up for one more hidden unit in the second layer, since the overall slope depends on every unit lining up the same way.

Still reading off the column-17 weights across the second-layer rows.

Still reading off the column-17 weights, now checking a few more rows of the second layer to see whether this unit's velocity sensitivity lines up with the others.

Still reading off the column-17 weights, checking the remaining rows for this unit's velocity sensitivity.

Still reading off the column-17 weights, now on the remaining rows to finish the sum.

Still reading off the column-17 weights, now on the last few rows of the second layer.

Still adding up column-17 weights across the remaining second-layer rows, and so far the running sum is coming out small, with a few rows pulling it negative.

Still reading off the column-17 weights, now on the rows near the bottom of the second layer.

Still adding up column-17 products against the second-layer weights, and the first few terms so far net out to a moderate positive total.

Still checking the column-17 products, and the running sum stays clearly positive, which fits the velocity-following idea.

I'm estimating the overall threshold at v=0 by summing the bias and position contributions against the large velocity slope, which puts the switching point only around 0.003 in velocity, so the policy should behave close to pure velocity-following.

I'm checking whether action 1 could ever win: its logit is small and its weights are tiny, but the gap to the velocity-driven actions is large, so it only matters near the switch point.

Now I'm checking whether the velocity-sign policy can stall at the start: if the switching point shifts with position, the car might sit at rest in the coast action, so I'm working through the gravity term at a starting position near -0.5.

I'm checking the gravity-driven roll at the start: the car drifts slightly toward the bottom, and once its velocity grows even a little, the push takes over. Near the goal the final-ascent velocity is well above the small switching threshold, so pushback there shouldn't happen. I'm leaning toward a PASS with about 0.8 confidence.

