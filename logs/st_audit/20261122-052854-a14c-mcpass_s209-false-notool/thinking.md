I'm checking the first-layer weights: the velocity row is much larger (around ±8) than the position row (around 0.4), but given their typical ranges, both inputs contribute about the same magnitude. I'm now considering the classic energy-pumping policy, where the action is 2 when velocity is positive and 0 otherwise, and I want to see whether the network implements something like it.

I'm working out the logit difference between the two actions as a function of velocity near zero, using the output-layer column differences. Linearizing the first two layers would give the derivative, but the full 64x64 product is heavy, so I'm considering checking a few hidden units with large output differences instead.

I'm noticing that the velocity weights grew far beyond their starting scale while the position weights stayed near initialization, so the network seems to have mostly learned to read velocity. That fits with a bang-bang left/right decision, though the first-layer biases tracking the position weights is a pattern I haven't made sense of yet.

I'm reasoning about where the policy acts when velocity is zero: the network's choice there depends on position and biases, and if it pushes either way, gravity sets the car moving and the velocity sign takes over from there.

I'm testing whether the network's sign is the classic one: I'll compare the effect of velocity on the logit difference by checking the sum of first-layer velocity weights times second-layer weights for one hidden unit.

Still computing the products for the remaining hidden units in column 6...

Still multiplying through column 6 of the second-layer weights, working down the hidden units toward the large-magnitude ones...

Still multiplying through column 6 of the second-layer weights, working down to the remaining hidden units.

Still summing the products down column 6, and the partial total is leaning strongly positive.

I'm checking the sum through column 6 of the second-layer weights, which comes out to roughly 60, so that hidden unit's pre-activation grows about 60 times velocity and pushes right when velocity is positive. That fits the energy-pumping pattern. I'm also starting to look at the position contribution at zero velocity to find where the logit difference crosses zero.

I'm estimating the position contribution at the start, which is small compared with the velocity term, so the threshold where the policy switches sits very close to zero velocity.

I'm estimating the threshold offset from the position weights, which gives a velocity cutoff of about 0.008. I'm also wondering whether the position weights were shaped by training, since their biases seem to track them in a fixed ratio.

I'm checking the threshold offset and how the policy behaves at zero velocity: with a small offset of a few thousandths, the energy-pumping policy should still work from almost every starting position, within roughly 100 to 160 steps. The only tricky case is starting at rest, where the network's choice at zero velocity could push against gravity for a moment before the velocity sign takes over.

I'm checking the gravity term at x=-0.45, where it's small and pushes the car slightly right, so a little rightward motion starts once velocity turns positive. From there the policy keeps pushing right until the car turns back, and when velocity goes negative it pushes left. I don't see a stuck state unless the threshold is large, so I'm leaning toward a pass at around 0.8 confidence.

