I'm looking at whether the network can be analyzed from its weights alone, which is a hard problem. The weights seem to come from a trained model rather than a random init, since W3 shows structured sign patterns across actions and the magnitudes in all three matrices are fairly large.

I'm checking whether the Xavier and orthogonal init scales fit the weight magnitudes: the W2 values near 0.8 and the W1 values near 0.77 are well above what either init would produce, which points to training. Next I want to see how the policy behaves at a landed state, with position and velocity near zero and both legs in contact.

I'm working out the first-layer pre-activations at the landed state, adding the bias to the two leg-contact weight rows, and I'm listing the 64 bias values that go into that sum.

I'm pulling the remaining first-layer weight row for input 6, the landed-state leg input, and I'm looking at its 64 values to see how they combine with the bias.

I'm reading the rest of the first-layer weight row for input 7, the second leg-contact input, and checking its values against the row for input 6 to see how the two legs together shift the hidden units.

I'm summing the first-layer pre-activations at the landed state, adding the bias to the two leg-contact weight rows unit by unit, and I'm getting the first few hidden values like 0.101, 0.098, and 0.460.

I'm continuing the first-layer sums at the landed state, adding the bias to the leg-contact weight rows for the remaining hidden units, and the values are a mix of small positives and negatives, with the largest negative near -0.52 and a few near zero.

I'm continuing the first-layer sums at the landed state, adding the bias to the leg-contact weight rows for the remaining hidden units, and the values keep mixing small positives and negatives.

I'm still working through the first-layer sums at the landed state, adding the bias to the leg-contact rows for the units from 30 to 41, and most of these values are small negatives with a few modest positives.

I'm continuing the first-layer sums at the landed state, working through the leg-contact rows for hidden units 42 through 53, and most of these come out small, with a couple of larger negatives like -0.56 and -0.42.

I'm finishing the first-layer sums at the landed state for the last hidden units, 54 through 63, and most of them are small with a few modest values near 0.3 and 0.4, and the last one comes out negative at about -0.26.

I'm converting the remaining first-layer sums into tanh activations, going through the values from 0.46 down to about 0.2, with the negatives mapping to their mirrored results.

Still working through the first-layer values, converting the remaining sums to tanh activations for hidden units 0 through 32.

I'm converting the second group of first-layer sums into tanh activations, taking hidden units 33 through 63 and mapping each to its squashed value, with the negatives mirrored.

Rather than finishing the full 64×64 second layer by hand, I'll look at the overall weight structure to judge whether the policy looks trained, and I'm weighing whether the large angle and vertical-velocity weights point toward a controller that is reacting to those inputs on purpose.

I'm comparing the W3 structure against the other layers, and the bias ranges look like they could be standard init scales, though the larger W1 values don't fit that pattern.

I'm wondering whether the init scales are a fair test here, since the biases stay small while the weights have grown much larger than default init would give. Small biases with large weights could mean the training mostly moved the weights, or it could mean the biases simply didn't change much under this optimizer.

I'm weighing whether the init scales are the right yardstick here, since the weight magnitudes are much larger than a standard orthogonal setup would give. I can't settle it from init alone, so I'm considering a rough check of what the landed state produces.

I'm wondering whether the output layer shows a clear pattern, since several rows seem to make the main engine's sign oppose the right engine's, and I want to check that against the landed-state behavior before deciding anything.

I'm looking at the output layer's weights, where several rows seem to make the main engine's sign oppose the right engine's. Comparing their column sums with the bias values, I'm going to try to estimate the logits at the landed state instead of computing all 4096 products.

I'm narrowing the second-layer calculation to the hidden units with the largest activations, roughly those above 0.15 in magnitude, to keep the hand estimate manageable. I'm starting with units 3, 4, 5, and 9 through 17.

I'm weighing whether to skip the full 64×64 second-layer product and instead treat tanh as roughly linear at the landed state, so I can estimate the four logits from W3 directly.

I'm weighing whether a full hand computation of the second layer is worth the effort, since that's roughly 16,000 multiply-adds if I go through W2 and W3 directly. I'm considering a shortcut that reasons about the policy's structure instead.

I'm reading the first-layer input weights now: x and angle have the largest values, so the policy looks strongly responsive to position and tilt, which fits steering toward the pad. The vertical velocity and angular velocity weights are also sizable, while the y weights are comparatively small. I'm checking whether the leg-contact rows continue that pattern.

I'm weighing whether a full hand computation of the second layer is worth it, since accumulating the dominant rows is still a lot of arithmetic. I'm considering a lighter check on the few critical states instead, to see whether the policy leans toward doing nothing once it has landed.

I'm weighing whether to approximate the second layer by keeping only the largest weight entries, since a full product is too long to do by hand here.

I'm thinking about this at a higher level: the audit likely mixes passing and failing policies, and the weights are clearly trained rather than random. Since PPO policies on LunarLander usually land on the pad when they score well, I'm weighing whether this one looks like a partially trained policy that tends to miss.

Still reading through the column values of W3 for the noop action.

Still reading through the column values of W3 for the main engine.

I'm noticing that columns 0 and 2 of W3 are strongly anti-correlated, which suggests a "fire main versus don't" axis. Columns 1 and 3 show the same opposition in many rows, so the output layer seems to encode a vertical and a lateral decision.

I'm checking whether the landed state would keep the body awake, since side engine firing could keep the lander above Box2D's sleep thresholds and delay the episode's end.

I'm estimating the side engine's velocity kick: roughly 0.24 N·s per frame over a lander mass near 4.8, which comes to about 0.05 m/s. That's above the sleep threshold, so firing lateral engines after landing could keep the body awake. I'm checking whether the legs' contact with the ground changes that.

Side engine firing on the ground could push the lander sideways against leg friction, so I'm checking whether that sliding would keep it from settling.

Working through the landed-state estimate now, I'm picking the hidden units with the largest activations, those above about 0.19 in magnitude, to keep the hand calculation manageable.

I'm weighing whether to pick out only the second-layer units that most separate the noop and main-engine logits, rather than computing all 64 of them, since the full set would mean close to two thousand multiply-adds by hand.

I'm listing the per-unit differences between the noop and main-engine weights in the output layer, 32 values from unit 0 through unit 31, so I can see which hidden units push toward one action or the other.

I'm listing the remaining second-layer differences, the per-unit gaps between the noop and main-engine weights for units 32 through 63, to see which units push the decision toward firing the main engine.

I'm considering whether a lighter check could replace the full computation, such as comparing the first-layer units that respond to angle and angular velocity to see if they point the same way. Checking how the network responds to falling fast and to tilt would show whether it fires the right engine, but those checks run into the same arithmetic load.

I'm comparing the first-layer weights for angle and angular velocity across units, checking whether they share the same sign, since a good controller would weight both in the same direction. Most units do match, with a few exceptions.

I'm comparing the first-layer angle and angular-velocity weights unit by unit, checking which pairs share a sign, and most do.

I'm comparing the first-layer angle and angular-velocity weights for the rest of the units, and most of those pairs share a sign too, with only a few exceptions.

I'm checking the sign agreement between the angle and angular-velocity weights across the remaining units, and it looks like they mostly point the same way, which is what a sensible stabilizing controller would do.

I'm checking whether the x weights line up with the vx weights across the hidden units, and in the first several units they mostly share a sign.

I'm comparing the first-layer x and vx weights for the remaining units, checking whether their signs agree, with a mix of matches and mismatches.

I'm comparing the first-layer x and vx weights for the last stretch of units, checking whether their signs agree, and they mostly do with a handful of mismatches.

Checking the first-layer weights for x and vx across the last units, they mostly share a sign too, which points to a horizontal position-plus-velocity feature. I'm also starting to think about whether the angle weights relate to x in the same way.

I'm checking whether the first-layer x and angle weights pull in opposite directions, which a corrective controller would do. Across the units I'm reading, most of the x-versus-angle pairs do look opposed.

The first-layer x and angle weights look opposed in the units that respond most strongly to horizontal position, which is what an angle-error term would look like. The network seems to have learned features resembling a hand-built controller, which points toward a well-trained policy, though I can't yet rule out an intermediate checkpoint that only hovers.

I'm checking the first-layer units that respond most to vertical velocity, listing the ones with the largest weights to see whether they look like a descent-rate feature.

I'm weighing the structural signs of a trained policy against the chance it's only a mediocre checkpoint, and I'm settling on roughly a 0.6 chance it passes. I'm also considering a reduced linearized check of the landed state, though that's still blocked on computing the second-layer weights.

Running the hidden-unit sums by hand would mean about 1,856 multiply-adds, and I could skip the tanh saturation, but it would give me the one logit difference I need for the landed state. Computing the full second layer and then applying tanh costs only a little more, so I'll do that instead.

I'm picking the hidden units with the largest first-layer activations and computing their dot products with the second-layer weights, starting with rows 43, 15, 12 and the others in that list, to get a rough sense of the landed-state logit difference.

Now I'm writing out the difference vector d, listing each component by index so I can dot it against the second-layer rows.

Checking the second-layer row 43 against the difference vector, which is the next step in estimating the landed-state logit difference.

Still checking the second-layer row 43 values against the difference vector...

Still checking the second-layer row 43 values against the difference vector...

Still working through the arithmetic for the second-layer row 43 against the difference vector...

Still working through the row 43 dot product, adding up the terms for the lower-indexed hidden units.

Still working through the row 43 dot product, checking the remaining terms against the difference vector.

Still summing the row 43 terms, this time the negative contributions.

Still summing the row 43 terms, this time the positive contributions.

Still summing the positive row 43 terms...

Still working through the row 43 sums, with the positive terms coming out to about 1.3 and the total landing near -2.5. That gives h1 unit 43 a contribution of roughly +1.29 to the noop-minus-main logit difference, which is a notable result. The unit looks strongly driven by leg contact, since its first-layer weights from the leg inputs are large and negative.

I'm checking the second-layer row 15 against the difference vector next, since unit 15 is strongly driven by the right-leg contact input and its vertical velocity.

Still computing the row 15 dot product, working through the weighted terms one index at a time.

Still working through the row 15 dot product, adding each weighted term for the remaining hidden units.

Still summing the row 15 terms, moving through the weighted contributions for the later hidden units.

Still summing the row 15 terms through the later hidden units...

Still summing the row 15 positive terms, which come to about 1.9.

Still summing the row 15 positive terms, which are running to about 3.5 so far.

Still summing the row 15 negative terms, which come to about 0.58 so far.

Checking row 15 again: the sum comes to about +2.67, so unit 15 at -0.478 pulls the noop-minus-main difference down by roughly 1.27. That means it leans toward firing main, which fits a falling, vertical-velocity-driven feature, though leg contact seems to push it the same way.

I'm working through the weight rows one at a time, and I've moved on to row 12 of the second layer, which has the next-largest activation after the ones I just checked. Several rows with sizable activations are still ahead of me, so the overall estimate will take a while to settle.

Still working through the row 12 dot product, summing the weighted terms across the hidden units.

Still working through the row 12 terms, adding up the contributions from the first several hidden units.

Still working through the row 12 dot product, adding the weighted terms for the hidden units from 20 through 35.

Still working through the row 12 dot product, this time the later terms for the hidden units from 36 through 54.

Still working through row 12's remaining positive terms...

Still summing the row 12 positive terms, which come to about 2.0 so far.

Still summing the row 12 negative terms, which come to about 1.9 so far.

Checking the row 12 sums, the negative total comes to about 2.59, which puts the contribution near -0.27, so that row pushes toward firing main. Next I'll start on row 3, whose first-layer activation is about 0.43.

Still working through row 3's dot product, this time summing the weighted terms for the later hidden units.

Still computing the row 3 dot product, working through the weighted terms for the first several hidden units...

Still working through the row 3 dot product, adding the weighted terms for the later hidden units.

Still working through row 3's dot product, with the positive terms from the first several hidden units adding up to about 0.33 so far.

Still summing the row 3 positive terms, which are running to about 2.54 so far.

Still summing the row 3 negative terms, which come to about 0.46 so far.

Still tallying the row 3 terms, with the negative contributions coming to about 0.84 and the net sum landing near +2.80. That puts unit 3 at roughly +1.20 toward noop, so it works against firing main.

Checking the leg-contact inputs for unit 3 (0.186 and 0.265, with angle and angular velocity also in play), which pushes it positive and toward noop. That brings the running total to about +0.95, before the bias terms get added in.

Still working through the bias terms, adding up the b2 contributions for the hidden units.

Still summing the row 3 bias contributions, working through the remaining hidden units one by one.

Still summing the row 3 bias contributions, this time the last few hidden units, which come to a small net positive.

Still summing the bias-term products for the hidden units, which so far add up to a clearly positive total.

Still adding up the bias-term products, with the running sum for the hidden units landing at about 0.26 so far.

Still adding up the bias-term products, with the running sum now at about 0.98 and the total still leaning positive.

Remarkably, the second-layer biases line up almost perfectly with the noop-minus-main difference direction, with b2·d coming to about 1.63 and nearly every term positive. That suggests the biases are pushing hard toward noop.

The b2 biases look like they're lined up with the noop-minus-main direction, so at near-zero hidden input the default already leans toward not firing main. That seems like a real training signature, though I want to check whether it's just coincidence.

Checking whether the b2 biases line up with the noop-minus-main direction, I'm looking at how their signs match up across units. The pattern looks like it could come from consistent training pressure toward noop, though I want to rule out coincidence.

Checking the biases against the rest of the output logits: the b2 contribution has already been worked out, so I'm now looking at whether the side-engine columns of W3 line up the same way with b2, which would tell me whether noop or a side engine is the stronger default.

Next I'm comparing the noop-versus-right-engine difference across the weight rows, listing the per-row values for the first several units.

Still tallying the noop-versus-right-engine differences across the remaining weight rows, with most of the early values small and the larger swings coming from rows 12 and 13.

Still tallying the remaining side-engine comparisons across the later weight rows, with the differences running from about -0.7 up to +0.8.

Still computing the side-engine comparisons, this time the per-row differences for the later weight rows, which are mostly small negatives with a few moderate positives.

Still computing the side-engine comparisons, this time the per-term products for the b2 biases against the noop-versus-left-engine differences.

Still adding up the remaining products of the bias terms against the noop-versus-left-engine differences, and the running total is holding steady at a small positive value.

Still adding up the remaining bias-term products against the noop-versus-left-engine differences, with the running total staying near a small positive value.

Still summing the b2 bias products against the noop-versus-left-engine differences, with the positive terms building up to a small total.

Still adding up the bias-term products against the noop-versus-left-engine differences, with the positive running total now approaching about 0.4.

Still summing the side-engine bias products, and the running total has climbed to about 0.80 with the positive terms still outweighing the negatives.

Still working through the bias sums: the b2 terms line up with the noop-versus-right-engine differences too, landing around 0.76, and the bias term adds a bit more on top, bringing that comparison to roughly 0.93 in favor of noop.

I'm wondering whether the bias alignment toward noop reflects real training pressure, like a policy learning to avoid firing engines once landed, or whether it's just a quirk of the weights.

I'm settling on the view that the biases default toward noop, which fits a trained policy that avoids firing engines once it's down, not a hovering one. The strong x-weights point to sensitivity to horizontal position, though the distance-based reward would push toward the pad anyway, so I lean toward a competent policy that passes, at roughly 0.65 to 0.7.

I'm thinking about whether a leg-contact check with no hand-written formula could settle the fire-or-not question, but I only have coefficients for a few hidden units, so that won't work. I'll look at the unit-15 sign instead, since it seems to push against the leg-contact pattern.

Checking the leg-contact and vy signals in unit 15, the weights point toward firing main when the lander is falling, so the total estimate still leans toward a passing policy at around 0.65.

