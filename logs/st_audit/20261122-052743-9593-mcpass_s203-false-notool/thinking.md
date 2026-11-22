I'm checking the scale of the first-layer weights: the velocity weights are large, the position weights small, so the layer is driven mostly by velocity. Position still adds a meaningful contribution, so both inputs matter. A simple rule is to push right when velocity is positive and left otherwise, which should solve Mountain Car.

I'm working out how the network's output responds to velocity, so I'm looking at the difference between the two action logits. Expanding the hidden layers in the near-linear regime, I can collapse the output weights into a single direction over the first-layer units and check its sensitivity to velocity, though that's a fairly heavy calculation.

Still reading through the coefficients...

I'm going through the remaining weight values, which are just a list of numbers, so I'm not drawing conclusions from them yet. To measure velocity sensitivity for each hidden unit I'd have to combine whole columns of the second-layer weights, which is a lot of arithmetic, so I'm considering checking only the units with the largest output-direction values.

I'm going to estimate how the output responds to velocity, but a full 64-term sum for every hidden unit is a lot of arithmetic. I'll instead test a few hidden units with large output-direction values and compare the result against a common prior that velocity-based switching tends to train well.

Now I'm going through the velocity weights for the remaining first-layer units, which is just a list of numbers again.

Now I'm going through the remaining velocity weights for the first-layer units, checking which ones are large enough to matter.

Still pulling out the second-layer weights for the next hidden unit, a column of raw numbers that I'll combine with the velocity weights.

Still pulling out the second-layer weights column by column, multiplying each by its velocity weight for the next hidden unit.

Still multiplying the second-layer column by the velocity weights...

Still multiplying the velocity weights against the second-layer column, working through the products one hidden unit at a time.

Still multiplying the second-layer column by the velocity weights...

Still multiplying the velocity weights against the second-layer column and summing the products for this hidden unit...

Still adding up the products for this hidden unit, now running the positive terms toward a subtotal.

Still summing the products for this hidden unit, now tallying the negative terms against the positive subtotal.

Tallying the positive and negative products gives a velocity slope of about 47.7 for this unit, which is strongly positive. That means at a small positive velocity its pre-activation climbs quickly, and since its output-direction weight is also positive, it pushes toward moving right whenever velocity is positive.

Checking whether the hidden layer's response to position lines up with the velocity-driven switching, and where the logit difference crosses zero at v=0 for different positions.

I'm checking whether the no-op action can win: its bias is clearly negative, and near the switching point the two movement logits sit roughly equal and above it, so no-op should only take over in a small region at most.

Next I'm computing the position sensitivity for hidden unit 3, weighting each second-layer entry by its first-layer position weight, so I can compare it against the velocity slope of about 47.7.

Still working through the second-layer weights for the remaining hidden units, checking how each one's position weight contributes to the overall offset.

Still multiplying the second-layer column by the position weights, term by term for each hidden unit...

Still multiplying the position weights against the second-layer column, term by term.

Still multiplying the position weights against the second-layer column, checking how each term shifts the offset for this hidden unit.

Still multiplying the position weights against the second-layer column, tallying the last few terms for this hidden unit.

Still adding up the positive products for this hidden unit's position sensitivity...

Still adding up the negative products for this hidden unit's position sensitivity, so I can net them against the positive subtotal.

Checking the bias term next: the second-layer biases are tiny, but the first-layer biases feed through the second-layer weights and could shift the offset by roughly ±0.05. So at p near -0.5, I'll see whether that offset changes the switching point.

Checking the threshold for this unit: the position term is about +0.14, so the switching point sits just below v=0, nearly at zero. That suggests a bang-bang controller that works from most starting states. I still want to see whether other hidden units behave the same way, since the weight pattern points that way overall.

Now I'm checking whether the slight right bias at the start, near v=0, is enough to get the car moving in a direction that works with bang-bang switching.

I'm checking whether the switching threshold could drift with position, since a position-dependent offset might break the push-right-when-moving-right rule near the hills. With the velocity slope near 48 and the position effect only around 0.3, the threshold stays very close to zero across the track, so the simple rule should hold.

I'm settling on a fairly confident pass, with the threshold staying close to zero across the track, so I'd put it around 0.85.

