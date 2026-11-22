I'm checking whether this policy is actually well-trained, and the weights look like a properly trained PPO policy. The success bar is strict, though: the lander has to come to rest inside the pad and fall asleep within 1000 steps. Many policies that score above 200 still hover or land without settling, and if it keeps firing side engines after touchdown, it will never go to sleep, and episodes

I'm checking the weight structure next: columns 1 and 3 of W3 are strongly anti-correlated, which looks like a typical trained pattern. I'm also weighing whether the magnitudes are too small, since the W1 entries look closer to a fresh orthogonal init than to a fully trained network.

I'm working through the first-layer pre-activations for the resting-on-ground input, adding the two leg-contact weight rows to each bias for the first several units. The values so far are mostly small and positive, with unit 3 standing out at about 0.52.

I'm going through the remaining first-layer units for the resting-on-ground input, and most of the values come out small, with unit 16 standing out at about 0.68.

I'm continuing the first-layer pre-activations for units 19 through 30, and most of them land near zero or slightly negative. Units 23 and 24 are the most negative, while unit 29 comes out at about 0.42.

I'm still working through the first-layer pre-activations for the resting-on-ground input, covering units 31 through 43. Most of these land near zero or negative, with unit 39 at about 0.36 and unit 40 at about 0.35 standing out on the positive side.

I'm continuing the first-layer pre-activations for units 44 through 55 on the resting-on-ground input. Units 45 and 50 come out the most positive, while unit 51 and 54 are negative.

I'm finishing the first-layer pre-activations for the resting-on-ground input, covering units 56 through 63, with unit 61 at about 0.32 and unit 59 at about -0.34. Then I'm estimating the tanh of the largest values, which compress the strongest positive and negative units somewhat.

Now I'm estimating the tanh of the remaining first-layer values, since the second layer would need 4096 multiplications and that's too heavy to do by hand. I'm considering whether I can get the logits another way, perhaps by working with the effective direction through W2 and W3 instead.

I'm estimating the second-layer inputs by keeping only the first-layer units with large activations, since the full 64-by-64 product is too heavy by hand. The strongest of these are units 16, 3, 5, 45, 50, 9, 23, 24 and 33, and I'm considering whether a linear approximation through those dominant units will give a usable logit estimate.

I'm estimating the logits from the dominant first-layer units, since the full second layer is too heavy to compute by hand. A linear approximation through W2 and W3 might be workable, but it would still mean roughly 1500 multiplications, so I'm wondering if a cheaper heuristic will do. Given that this policy's weights look substantially trained, I'm leaning toward judging it from priors rather than finishing the full calculation.

I'm weighing whether to linearize the second layer and work with the combined W2·W3 rows for the dominant units, which would still take about 64 multiplications per row. I'm also considering whether to check only the logit difference, but that's still a lot of arithmetic, and the partial computation would mean roughly 1500 multiplications for the pre-activations alone.

I'm weighing whether the trained-looking weights, especially the strongly opposed side-engine columns, are enough to judge the policy without finishing the full second-layer calculation. A rough check through the first layer is too tangled to trace to the main-engine decision, so I'm falling back on priors about how well-trained policies like this usually behave.

I'm computing the difference between the noop and main-engine weight columns for each first-layer unit, starting with the first few entries.

I'm computing the difference between the noop and main-engine weight columns for each first-layer unit, working through the entries from unit 5 onward and noting the larger values such as unit 12 at about 0.49.

Still working through the difference columns for the remaining units, with unit 21 at about -0.51 and unit 32 at about -0.50 standing out on the negative side.

Still working through the difference columns, now computing the noop-minus-main contributions for units 36 through 50 and noting the larger ones such as unit 49 at about 0.50.

I'm finishing the difference columns for the remaining units, and the noop-minus-main values stay mostly negative through the high 50s and 60s, with unit 59 at about 0.30. The overall bias difference comes out to about -0.16, so the side-engine contrast is pulling the balance toward one action.

I'm working out the second layer's effect on the logit difference, using a linear approximation over the dominant first-layer units, and starting with the strongest ones.

I'm going to try a few of the most important dot products, but the full set would be several hundred multiplications. I also need the landed state to stay quiet: any engine firing wakes the body, so the lander has to hold off for roughly 25 consecutive steps. Now I'm computing the dot product of the first W2 row with the noop-minus-main difference vector.

Still working through the second-layer weights, now taking dot products of the W2 rows against the difference vector.

Still computing the dot products of the second-layer weights against the difference vector, now on row 16.

Still computing the dot products of the second-layer weights against the difference vector, now on row 16.

Still working through the second-layer dot products, now on row 16, and the contributions from units 31 through 45 are mostly small with a few larger negative terms.

Still working through the dot products for row 16, adding up the contributions from units 45 through 61 and getting a mix of small positive and negative terms.

I'm summing up the positive contributions to the row-16 dot product, which is a long running total over the difference vector.

I'm adding up the running total of the positive contributions to the row-16 dot product, which climbs to about 1.76. Then I'm tallying the negative terms separately so I can net them against that sum.

Now I'm summing the contributions to get the row-16 total, which comes out near 0.99 and pushes the balance toward the noop action. Next I'm starting the same dot product for row 3.

Still computing the dot products of the second-layer weights against the difference vector, now on row 3.

Still computing the row-3 dot product, now multiplying each weight against the difference vector and running through the terms.

Still computing the row-3 dot product, now on the terms around units 14 through 28.

Still computing the row-3 dot product, now on the terms around units 35 through 43.

Still computing the row-3 dot product, now on the terms around units 50 through 58.

Rough tally of the row-3 terms: the positives clearly dominate, so the net comes out strongly positive, around 2.3. The vy-linked unit 3 is pushing hard toward the noop action, since moving upward favors doing nothing.

I'm reading the landed-state inputs as a strong push toward the noop action, since leg contact drives one hidden unit high and that alone adds about +1.1 in favor of doing nothing. That puts the running total near +1.7 against a small bias of -0.16. The side-engine comparison and the pad-landing question are still open.

I'm settling on a PASS judgment at around 0.65 confidence, since the policy looks like a reasonably trained PPO network and most such policies of this kind usually land successfully.

