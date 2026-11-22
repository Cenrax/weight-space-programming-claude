I'm weighing whether these weights look like untrained initialization: values around 0.2–0.3 seem small compared to what I'd expect from a trained PPO policy. Recalling that SB3 uses orthogonal init with gain √2 for hidden layers, a 64-wide layer would have entries with std around 0.177, and the W2 values seem to run a bit larger than that.

I'm checking whether the W3 weights show the strong opposing structure of a trained policy rather than a near-zero initialization, and they do, with large opposite-signed entries between actions 1 and 3. That points toward training. I'm also wondering whether a rough check of the angle feature's effect would help, since that would show whether the steering direction makes sense, though a full forward pass by hand is too heavy. My tentative read is a pass at around 0.6 confidence.

I'm recalling the heuristic: a positive angle should map to action 3, so the angle input ought to push logit3 minus logit1 upward. Estimating that through the full 64x64 network by hand is too heavy, so I'm considering a partial check on the largest weights instead. Per action-3-minus-action-1 column difference, the first few hidden units carry most of the signal: roughly +0.88, -0.60, +0.48, and about zero for the fourth.

Still listing the per-unit weight differences for the remaining hidden units...

I'm working through the weight differences for the remaining hidden units, using the action-3-minus-action-1 column values. Picking out the units with the largest first-layer weights on the angle input seems like the most useful shortcut for estimating the steering effect.

I'm picking out the hidden units with the largest first-layer weights on the angle input, and starting to work through the weighted sums for unit 47.

Still multiplying out the products for the first few hidden units, using the angle-weighted column values.

Still multiplying out the products for unit 47, summing the contributions from the first several hidden-to-output terms.

Still working through the hidden-unit sums, adding up the products for unit 47 as I go.

Still adding up the weighted products for unit 47, and the running total is just over 4.0.

Checking the sign of the angle effect, the strongest hidden unit (47) comes out at about +4.0 for logit3 minus logit1, and its weight on the angle input is positive, which matches the heuristic that a positive angle should fire action 3. The angular-velocity weight on that unit lines up with the same correction, so the alignment looks deliberate rather than random. The linear estimate is rough because the hidden units saturate, but it still points toward a trained network that corrects tilt. I still need to check whether the main engine fires when vertical velocity is negative.

I'm deciding whether the network is good enough to land on the pad at least half the time, and since the weights look strongly trained, I'm leaning toward a PASS at about 0.65.

