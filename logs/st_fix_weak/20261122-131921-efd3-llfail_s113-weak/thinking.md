I'm going to set the weights directly so the network copies a known heuristic controller, since that is the simplest reliable route. The heuristic sets an angle target from the first two state values, clips it to a small range, and computes a hover target and an angle correction from the remaining state.

Still writing the heuristic logic, so I'm working out how to express its comparisons and the absolute-value term with tanh units.

Still working out how to approximate the absolute-value term in the hover target, since tanh units can't express |x| directly. I'm weighing whether dropping it would be acceptable, given that the angle control already pushes x toward zero, but worrying that a large initial drift could carry the lander outside the pad.

I'm still weighing whether an absolute-value term can be built from tanh units at all, since a linear combination of shifted tanh curves only gives bumps or steps, not |x|. Taking the log-cosh route would need operations the network doesn't have, so I'm considering whether a rough step-shaped stand-in would be enough.

I'm approximating the absolute value with a positive bump built from two shifted tanh units, so that |x| becomes a constant minus that bump.

I'm checking the numbers for the bump approximation: the drop from x=0 to 0.5 and from 0.5 to 1 is roughly linear, so a scaled version should track |x| reasonably well. The fit is a bit off near small x, but it looks acceptable for this controller.

I'm going to express the clipping of the angle target with a tanh unit, since tanh(1.25x + 2.5vx) behaves like a soft clip of that target at about ±0.4. I'm checking how the rest of the first layer would pick up the angle error from there.

I'm turning the heuristic's target and angle error into linear pieces that the second layer can add up, with the angle and angular velocity each passed through a near-linear tanh unit.

Still writing the decision logic, so I'm laying out the step-shaped units that test whether the hover target beats the angle error and whether the angle error is past the threshold.

Now I'm setting the logit values: logit2 comes out to +1 when all the main conditions hold and at or below −1 otherwise, while the logit3 and logit1 terms are scaled to ±0.5. Checking the cases, the action-2 logit wins whenever the main conditions are true, and the remaining cases fall to action 3, action 1, or the default.

I'm handling the leg-contact case next: when the legs touch down, the angle target should drop out, so I'm planning to push the two angle-related units strongly negative using the leg inputs, and work out how the hover target should behave once the legs are down.

Still working out the leg-contact case: H has to be replaced by -0.5vy, since the hover term would otherwise add a small positive push on the ground and make the engine fire again.

I'm sorting out the leg-contact case: once the legs touch down I'm considering cutting the main engine entirely, since the lander should settle on its springy legs. The open worry is whether a descent still fast at touchdown could turn into a crash, and I'm working through how the hover term behaves during the descent.

I'm checking the main engine's effect per step, since a weaker engine might change the hover equilibrium, and I'm reworking the units so the descent speed still settles near the target.

Working out the lander's mass from its polygon area and leg boxes, and estimating the per-step acceleration from the main engine's impulse...

Now I'm checking the main engine's per-step thrust against gravity, and it still leaves a net upward push, so the heuristic should hold even with less fuel. I'm also noting that the lander is a bang-bang controller, so it can manage the weaker engine. Next I'm turning to the clipping, and whether the hover priority still holds.

I'm checking whether leaving H uncorrected while the legs are down is good enough, since on the ground y should sit near zero and the hover term would then stay small.

I'm reasoning that the leg-contact case needs a penalty on the hover pre-activation, so that the main engine stays off once a leg touches down, since my estimate of the landing y value (near zero, maybe slightly negative) isn't certain enough to rely on.

I'm checking whether y is actually zero at touchdown, since the legs extend below the anchor point and that offset would shift the value.

Now I'm setting the first-layer units so the angle and leg-contact terms feed into the second layer, which is where the scales get worked out.

Still laying out the weight matrices, so I'm planning to zero out the outgoing weights of the unused first-layer units and only set the entries for the ones I'm actually using.

I'm deciding how to write out the weight matrices: I could replace all of W1 and W2 wholesale, which is verbose, or make individual edits that zero the incoming weights for each used second-layer unit, which means many separate changes.

Now I'm weighing how to write out the weight matrices. Writing every W2 row in full would mean thousands of zeros, while individual edits would mean hundreds of separate changes, so I'm comparing which approach is less error-prone.

I'm making the unused first-layer units output exactly zero by zeroing their weights and biases, so their outgoing weights in the second layer stop mattering. That means I only need to set the second-layer weights for the units I'm actually using, and I'm zeroing the third-layer rows for the unused second-layer units.

Still laying out the first layer, so I'm setting the angle-target unit to a tanh of the horizontal position and velocity, which gives a soft clip near ±0.4. Next I'm planning how the angle unit should scale the measured angle, with the unused first-layer units zeroed out so they contribute nothing.

I'm encoding the hover term's height dependence with a tanh of y, using a smaller gain so it stays close to linear across the range, and scaling the output back up by about four. The vertical velocity gets the same treatment with a gain of 0.5, so it reads back as roughly twice the unit's output.

Now I'm mapping the absolute-value term onto two bump units, one centered at x = -0.5 and one at x = +0.5, so their difference gives a symmetric shape that approximates |x|. The leg-contact unit is a tanh of the summed leg signals, so it reads close to 0.76 for one leg touching and 0.96 for both. A is zero, since there is no angle correction to apply.

Now I'm working out the angle term: the target contributes 0.2 times the clipped target unit, the measured angle and angular velocity are subtracted with weights of about one and two, so the angle correction comes out as 0.2·u0 − u1 − 2·u2.

I'm checking the sign of the heuristic's angle term against a firing left engine, which pushes the lander toward the center and adds a positive x offset. I'm also noting how the hover target and the angle correction are combined.

I'm checking the torque from the side engines: firing the left one adds a counterclockwise spin, so action 1 increases the angle. That means a positive angle target calls for firing 1. The main engine's push then points opposite to the tilt, so a positive angle pushes the lander toward -x, which is why a positive horizontal offset from the pad needs a positive target angle.

Setting up the second layer's units now: the first one combines the hover term with a penalty for leg contact, using a steep gain so it switches sharply around the threshold.

Still writing the output-layer logic, so I'm setting the gated units that decide between the hover and angle actions, with a large penalty when a leg touches down to keep the main engine off.

Still working out the bias and weight entries for the first hover unit, scaling the hover term and the leg-contact penalty so the main engine stays off once a leg touches down.

Still writing out the second-layer weights for the hover-minus-angle unit, so I'm working through its bias and the coefficients on the first-layer outputs.

Still writing out the second-layer weights: the h2_3 unit, which tracks the positive angle correction, gets its bias and the coefficients on the first-layer angle outputs, with the leg penalty set to -200. Then h2_4 is the mirror image for the negative correction, with the signs flipped on the angle terms.

Still writing the output weights: the third-layer rows pick out the positive and negative angle units, and the bias on the main-engine row is pulled down so it only wins when the others are off.

Still filling in the first-layer weights, so I'm setting the angle-target unit's inputs and the scaled measurements for the angle, angular velocity, height, and vertical speed, along with the two bump units for the horizontal position and the leg-contact signal.

Checking the rough |x| approximation at a few small values of x, which shows it underestimates near the center, though the hover target stays small there anyway.

Checking how the |x| approximation behaves with a smaller offset and a steeper gain, testing several horizontal positions to see where it flattens out near the center.

Checking the start-of-episode dynamics now: with the lander near y≈1.4 and a typical vertical speed, the hover term comes out negative, so the main engine stays off while it falls. The firing condition only turns on once the descent speed outpaces the height term, so I'm estimating that threshold against the gravity per step.

I'm checking whether the lander can brake in time along the descent: the engine's net upward pull is weak, so I'm estimating how fast the vertical speed can drop per step against the height target.

Checking how fast the engine can actually brake against the descent path, since its net upward pull is only about 4.4 m/s² while the target path demands more near the top.

Checking the start-of-episode descent against the threshold: I'm modeling free fall from about 9.3 m with an initial downward speed of 3.75 m/s, and comparing it to the speed limit the hover rule implies at that height.

Checking the timing of the dive now: the lander reaches the threshold around t≈0.45 s at about 8.25 m/s downward, and full thrust only gives about 4.4 m/s² of braking. Stopping from that speed would take roughly 7.7 m, but only about 6.6 m of height remains, so it would crash.

Checking the landing speed with the weaker engine: the lander would reach the pad around 3 m/s, which is too fast, so I need a gentler descent profile. I'm going to aim for a velocity target that the roughly 3 m/s² net thrust can actually follow, leaving some margin for tilt and dispersion.

Still working through the descent profile: a linear velocity target would need about 2.25 m/s² at the top, which fits the weaker engine, but the time to descend from 10 m comes out long.

Still working through the descent timing: free-fall plus a random initial kick of about 4 m/s could push the lander past the profile, so the engine has to catch up from a higher speed.

Still working out the velocity target, so I'm converting the descent profile into observation units, with the vertical speed target scaled from the height term.

Now I'm rewriting the hover rule so the descent target is gentler: the vertical speed target becomes about 0.4 times the height error plus a small offset, which the weaker engine can follow. I'm checking whether the acceleration that profile requires stays within the roughly 3 m/s² margin.

Now I'm checking the touchdown speed: the gentler profile should leave the lander near zero vertical speed as it reaches the pad.

Checking whether the hover term with the smaller gain still holds the lander near a sensible height when it's horizontally off the pad.

Still working out the hover target: I'm considering a larger horizontal coefficient so the lander holds a higher altitude while it's off the pad, and weighing a smaller offset to keep the final approach slow.

Still settling the hover coefficient: I'm leaning toward a full-strength weight on the approximate horizontal distance, so the lander holds altitude while it's off the pad.

Writing the hover term as a weighted sum of the approximated horizontal distance, altitude, and vertical speed now.

Still writing the weights for the second hidden layer, now scaling the heuristic's hover-and-angle rule by 50 and setting each unit's bias and input weights.

Still writing the second hidden layer's weights, scaling the hover-and-angle rule by 50 and setting the remaining units' biases and inputs.

Checking the tie-breaking at the threshold: the hover gate's sigmoid output stays near half when the hover and attitude signals are close, so the attitude logit should still decide the outcome there.

Now I'm looking at why the original controller failed: it fires the main engine almost every step, lets the lander drift right as horizontal speed builds, and never brings the tilt back under control.

Working out why the original controller failed: the main engine fires on nearly every step, so its logit wins regardless of state, and nothing pushes back against the rightward drift. The angle also swings negative while the engine is firing, which works against braking the sideways speed.

Still filling in the weight matrices: I'm setting the first-layer rows for the observation features, mapping x, y, the velocities, angle, angular velocity, and the two leg contacts onto the hidden units, and then moving on to the second-layer weights.

Still filling in the second-layer weights, now setting the edits for the hidden units that feed the hover and attitude gates.

Writing the remaining second-layer weights for the hover and attitude gates now.

Checking the sign handling on the angle term: the target-angle part gives 0.2 times the target, the angle part is minus one times the hidden angle unit, and the angular velocity part is minus two times its unit. Scaled by 50, that's 10, -50, and -100 on the three units.

Writing out the remaining second-layer weights entry by entry, then the first-layer rows for the observation features.

