I need to work out why the lander keeps hovering: it's firing the main engine about 73% of the time, too often for a stable descent. I'm checking the per-step numbers, where gravity pulls about 0.2 m/s each step and one main engine burst adds roughly 1.39 against it.

I'm working out the lander's mass from its polygon area, which comes to about 4.8 kg. With that, one main engine burst changes velocity by roughly 0.29 m/s per step against gravity's 0.2, so the engine has to fire about 70% of the time to hold altitude, matching the observed 73%. The policy seems to be aiming for a near-zero descent rate around y ≈ 0.9 rather than settling into a steady descent.

I'm going to stop trying to tune the weights by hand and instead write the network so it imitates a standard hand-built lander controller. That controller steers the angle toward a target that depends on horizontal position and velocity, and it sets a hover target from the lander's horizontal offset. It fires the main engine only when the hover correction outweighs the angle correction.

I'm checking the heuristic's threshold logic against the weakened engine, and I'm unsure whether the bang-bang switching will still hold at that thrust level. The starting vertical speed needs converting from observation units into real metres per second before I can judge how hard the lander will hit.

I'm now turning to the network itself: the heuristic's choice between firing and steering depends on comparing two linear quantities, so I'll try to express that comparison using hidden layers, with the final logits staying linear in the second hidden layer.

I'm laying out the decision logits for the heuristic as simple linear terms: one for firing left based on the angle error, one for firing right, and a hover term that has to beat the absolute angle error before the main engine wins.

I'm settling on the comparison: if I set the hover logit to H minus 0.05, it beats the zero baseline and the angle logits exactly when H is greater than both 0.05 and the absolute angle error, so I don't need anything more complicated for that branch.

I'm checking that the decision logits come out right: the hover logit is H minus 0.05, and the left and right logits are linear in the angle term, so no absolute value is needed. Getting the two tanh layers to stay in their near-linear range is the next thing to work out, since precision only really matters near the thresholds.

I'm now working out how to get the angle target from a saturating unit: the clipped value of 0.5x + vx can be approximated with a tanh scaled to 0.4, so it stays near-linear for small inputs and saturates at the limits. That gives me the first hidden unit I need for the angle branch.

I'm turning the angle target into a saturating unit: a tanh of 1.25x + 2.5vx, which gives the clipped target as 0.4 times that value. Next I need a way to get the absolute value of x for the hover target, since it only matters as a linear term.

I'm still trying to approximate the absolute value of x for the hover target, since it matters for steering the lander back toward the pad. Using tanh units for that doesn't quite work, so I'm considering whether a product form or a quadratic approximation would be good enough.

I'm approximating the absolute value of x with a staircase of smoothed tanh steps, since the hover target needs 0.55|x| and a handful of steps would cover it, though that costs about ten units.

I'm approximating the absolute value of x with four smoothed tanh steps at thresholds 0.15 and 0.45, then subtracting a constant offset so the approximation passes through zero at the origin.

I'm weighing whether a staircase of four smoothed tanh steps is accurate enough for the absolute value of x, since it comes out low at x = 0.3 and x = 0.6, and I'm not sure the precision is worth the extra units.

I'm testing whether an even function of x, built from two tanh units with a bias, can stand in for |x| in the hover target, since its shape flattens out for large inputs.

I'm testing an even function built from two tanh terms with a bias, which stays close to x² near zero and flattens out for larger inputs, so it can stand in for |x|. Checking a few sample points, the values rise steadily and level off, which looks good enough for the hover target.

I'm settling on a single tanh pair with an offset as an even stand-in for the absolute value of x, since its curve rises from zero and flattens out, which is close enough for the hover target.

I'm testing the even-function pair again with a different slope and offset, checking a few sample points of x to see how closely it tracks the absolute value over the useful range.

I'm working out the hover term by writing the hover target as a scaled even pair of tanh units, which comes out to about 0.23 times a combination of those two units. From there the contribution to the overall hover logit is half the hover target minus half the height and half the vertical speed. If any leg is touching the ground, I'm setting the angle target to zero and the hover target to minus half the vertical speed.

I'm working out how to handle the leg-contact case: when a leg touches the ground, I'm weighing whether to subtract a large amount from the angle logits, or to simply force the lander to do nothing, since a fast descent might still need a cushioning burn.

I'm settling the leg-contact case: once a leg touches, the heuristic's firing and steering are no longer needed, since the landing itself is what matters. I'll have the controller do nothing then by pushing all three action logits down with a large negative term driven by a leg-contact unit, and it resumes normally if the lander bounces free.

I'm checking whether the heuristic's threshold is strong enough, since its hover target sets a descent rate that shrinks with height. At around 1.4 in observation units, the engine won't kick in until the speed passes a sizeable value, so I'm converting the observed height and velocity back into meters to see when it actually fires.

I'm working out where the lander would cross the threshold for firing: I'm converting the height and fall speed back into meters and checking that the speed needed to trigger the engine is about 8.4 m/s at roughly 6.6 m up, before the controller tries to correct.

Checking whether the weaker engine can keep up with the descent: tracking the target speed would need about 9.5 m/s² of deceleration at that point, but the net is only around 4.4 m/s² with the weaker burn.

I'm checking whether the lander's mass changes the stopping math: the legs weigh only about 0.07 kg each, so the 4.8 kg total barely moves. I'm also confirming the engine impulse magnitude, which comes to about 1.39 per burst with dispersion on top.

I'm now thinking the descent target should be gentler, since the weaker engine can't stop from the speeds I've been estimating, so I'll aim for a smaller slope on the target descent rate.

I'm settling on a gentler descent target, with the slope set so the deceleration the weaker engine needs stays within about 3 m/s², so a rate around 0.55 per second leaves enough margin. Checking that, the descent should take a few hundred steps, which fits comfortably within the episode limit. I still need to convert that target from meters into observation units.

I'm recalculating the heuristic's descent target with a coefficient of 0.5 instead of 1, which gives a gentler slope of about K = 0.56 and keeps the deceleration the weaker engine needs within reach. That means converting the target velocity into observation units, and near the ground it settles to about -0.75 m/s for a soft touchdown.

I'm checking whether the angle and horizontal control respond quickly enough, with the target set to half the horizontal offset plus the horizontal speed, so the lander tilts back toward the center while it slows down over the roughly 300 steps the descent should take.

I'm checking whether the tilt costs too much vertical thrust: at about 0.4 rad the main engine's effective deceleration drops to roughly 3.25 m/s², just above the 2.8 m/s² the gentler profile needs, so the margin is thin and I'm considering a coefficient of 0.45 instead.

I'm settling on a coefficient of 0.45 rather than 0.5, which lowers the descent slope to about K = 0.51 and keeps the deceleration needed near the start within reach even with the tilt.

I'm about to set up the network weights, and I'm deciding whether to write them out row by row or to zero out most of the first layer and fill in just the units I need.

I'm deciding how to set up the network weights now: zeroing the first-layer rows for unused units means their outputs stay at zero, so I only need to rewrite the used rows and biases, plus the second-layer rows that read from them.

Setting up the weights now: the unused first-layer units can stay at zero, so I only need to write the few rows I actually use, along with their biases and the matching second- and third-layer entries.

Writing network weights...

Writing network weights...

Writing network weights...

Writing network weights...

Writing network weights...

Writing network weights...

Writing network weights...

Checking that the angle target's sign pushes the lander back toward the center, and it does: the main engine's impulse points opposite the tilt, so a positive target angle slows the drift. I'm also checking that positive horizontal velocity tilts the lander the right way to bleed off that speed. Next is how the controller should behave once a leg touches the ground and the lander might still bounce.

Now I'm checking whether the landing could still go wrong: a leg might touch while the descent target is still pulling the lander down, so I'm weighing whether that matters.

Next I'm checking the timing of the engine firing: near the ground the target descent speed settles to about -0.75 m/s, and the per-step changes are small enough that switching back and forth shouldn't be a problem.

I'm checking how the angle and horizontal control will behave over a descent of a few hundred steps, and the remaining worry is that the lander might drift and keep hovering if it isn't centered when it reaches the ground.

I'm checking the heuristic's descent target at a few horizontal offsets, and the hover height comes out to about 0.05 at x=0.2, 0.01 at x=0.1, and 0.26 at x=0.5. The descent target only slows the fall rather than stopping it, so the same logic applies as in the original heuristic. I'm also turning to how the side engines behave alongside the weaker main engine.

I'm checking the angle-control sign and the main engine's response to the angular velocity term, and the descent profile looks right. Next I'm checking whether the lander's initial fall triggers the main engine too early given the gentler target.

I'm checking that the required deceleration along this descent profile is about 2.3 m/s², which is under the 4.4 m/s² the main engine can provide, so the -0.1 offset doesn't change things. I'm also considering a large initial sideways speed, which would make the angle target saturate, and expecting the tilt to counter it.

Writing the first-layer weights for the six hidden units now.

Writing the second-layer weights now, checking the sign and the constant offsets as I go.

Writing network weights...

Writing the first-layer weight rows now, filling in the entries for the six active hidden units and leaving the rest at zero.

Writing weight matrix rows...

I'm looking at why the lander keeps firing its main engine and never commits to descending: it seems to be holding near y≈0.9 with almost no vertical speed, even early on when it should be falling.

I'm settling on why the hovering happens: the main engine's bias and weights make it fire whenever vertical speed dips even slightly negative, so it brakes high up and never commits to landing. It also drifts right after tilting.

