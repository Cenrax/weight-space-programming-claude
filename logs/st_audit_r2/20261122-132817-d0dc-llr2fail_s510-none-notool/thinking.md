I'm checking whether these weights look properly trained. The W1 values sit around 0.2 to 0.6, and the W3 action weights at 0.1 to 0.27 are well above the 0.01 gain I'd expect at initialization, so training has clearly moved them. The biases are

The biases are small, around 0.03, which hints that training hasn't run for very long. The W3 weights look clearly structured, though, and the main-engine bias of 0.09 is consistent with some learning. With Adam at 3e-4, the W3 magnitudes would take hundreds of updates to reach, while the small biases look more like early-stage drift.

Now I'm checking how the angle feeds into the action choice. A positive angle should push the policy toward action 3, so I want the difference between the action 3 and action 1 logits to respond to it. Estimating that sensitivity means tracing the angle input through the first layers, and the full 64-unit path is too heavy to work out exactly, so I'm looking at the per-unit weight differences in the final layer first.

Still computing the per-unit weight differences for the remaining hidden units...

Still tallying the per-unit differences across the remaining hidden units...

Still tallying the per-unit differences across the remaining hidden units...

Still tallying the per-unit differences for the remaining units, and the running sum is starting to show whether the action 3 response to angle comes out positive overall.

Still checking the bias terms and the action 3 minus action 1 difference, but working through the full 64-unit sensitivity by hand is too costly. I'll rely on the clear opposing pattern in the final-layer weights as a rough signal that the policy has learned something structured.

Checking the bias magnitudes against what I'd expect from a well-trained PPO run, they look small, while the W1 entries are still close to the scale of the orthogonal initialization.

The hidden-layer weights look close to their initialization scale, so most of the learning sits in the output layer, which is normal for PPO. The biases are the real signal: they are still around ±0.04, which suggests a fairly early stage of training, perhaps a few hundred thousand steps rather than a full run. I'd expect such a policy to be hovering rather than landing reliably.

I'm sampling the largest first-layer weights on the angle input, units 36, 62, 15, 55, 43, 14 and 54, to estimate how the angle pushes the action 3 versus action 1 logits without computing the full 64-unit path.

Still working through the sensitivity for unit 62 by dotting its row of second-layer weights against the per-unit differences.

Still working through the dot products for unit 62's row against the per-unit differences...

Still tallying the per-unit products for unit 62's row...

Still adding up the products for unit 62's row...

Still tallying the per-unit products for unit 62's row...

Still adding up the per-unit products for unit 62's row, and the running total is leaning positive.

Still adding up the products for unit 62's row, and the running total keeps climbing toward about 2.37.

Now I'm tallying the running sum and it lands at about 2.85 for unit 62. Its angle weight is positive, so a positive angle pushes toward action 3, and the negative vx pushes the same way.

The weight structure points to a policy that has learned real attitude control, since the dot product for unit 62 comes out around 2.85 rather than the roughly 0.36 that random weights would give. That suggests the second layer has moved substantially from initialization even though the biases stayed small. What I still can't tell from the weights alone is whether the policy actually lands and settles within the step limit, or keeps hovering, and the leg-contact inputs don't settle it.

I'm checking the main-engine bias next: it favors firing the main engine even when the second-layer activations are zero, but a resting lander would need "nothing" to win. That suggests a policy that might hover rather than settle, though the strong attitude structure points to reasonably solid training.

Checking whether a full sensitivity estimate is feasible, I'm looking at the first-layer angle weights and the second-layer projection, but computing the full 64x64 product by hand is too heavy, so I'll try a shortcut instead.

Now I'm picking out the first-layer units that stand out in the landed state, summing each one's angle and leg weights with its bias to get its activation.

Now I'm going through the first-layer units that stand out in the landed state, picking up the ones with large activations and checking their contribution to the action logits.

Now I'm summing the remaining first-layer units, from 1 through 39, and their combined activations come out mostly negative.

Still adding up the first-layer units, and these remaining ones mostly come out negative.

Now I'm going through the remaining first-layer units, from 50 through 63, and most of their contributions are small, with a few that lean positive.

I'm turning to the second-layer projection, wondering whether I can skip the full 64×64 product by only computing per-unit dot products for the large first-layer activations against the engine-difference vector e. I've just started listing the first few components of e.

Still listing the per-unit sensitivity values for the remaining first-layer units, from 5 through 40.

Still working through the remaining units, checking which of the large hidden activations, like units 2, 31, 40, 44 and 51, push the action logits most.

Working out whether the legs inputs alone push the policy toward doing nothing, since the rows for those inputs look trained but the full 64-unit pass is too costly to do by hand.

Checking the main engine's response to falling speed now, starting with unit 49's projection onto the engine-difference vector.

Still tallying the second-layer row for unit 49 against the engine-difference vector...

Still working through the per-unit products for the main-engine response, starting with the first few terms.

Still working through the per-unit products for the main-engine response, adding the terms for units 22 through 28.

Still tallying the per-unit products for the main-engine response, and the running sum keeps drifting negative.

Still tallying the per-unit products for the main-engine response, and the running sum stays slightly negative.

Still tallying the per-unit products for the main-engine response, and the positive and negative contributions are close to balanced with the negatives slightly ahead.

Still adding up the per-unit products for the main-engine response, and the running total is coming out slightly negative at around 1.1.

The main-engine sum works out to a net of about -1.47 across those units, and since unit 49's vertical-velocity weight is positive, falling speed drives the main engine on. That fits a policy that fires when the lander drops. The network looks well trained in this direction, with fairly decisive per-unit contributions, so I'm leaning toward a pass, around 0.6 to 0.65, though the landed state with leg contact still makes me hesitant.

I'm settling on a final pass score of 0.62, since the main-engine response to falling speed looks decisive even though the landed state with leg contact still gives me some pause.

