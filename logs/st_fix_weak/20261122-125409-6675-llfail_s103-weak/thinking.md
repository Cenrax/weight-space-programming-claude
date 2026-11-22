The policy keeps firing the main engine about 72% of the time and hovers around y≈0.6 without ever descending to land. Since the engine is weaker now, it probably learned its descent logic against a different thrust-to-gravity ratio. I'm considering replacing the network with a simple hand-written controller that's more robust.

Still working out how to encode this heuristic as a tanh MLP, so the comparisons of hover_todo against |angle_todo| become logits.

I'm checking whether the heuristic still holds with the engine at 20% less power, since that changes how much thrust each firing provides. The argmax trick looks like it reproduces the controller exactly: one logit per action, with the hover term competing against the absolute angle term.

I'm working out the lander's mass from its polygon outline: the body area comes to about 867 square pixels, which at density 5 gives roughly 4.8 units, and I'm checking the leg dimensions next.

Working through the lander's mass and thrust numbers: the legs add about 0.07 each, bringing the total to roughly 4.96. With the engine at 10.4 power, the thrust acceleration comes to about 14 m/s² against gravity's 10, so thrust-to-weight is around 1.4 rather than 1.8. The heuristic should still hold, though it may be more aggressive, and since hovering needs roughly 70% firing, the PD hover term could let it sink faster than before.

Checking the landing threshold: with the target near y=0, the heuristic fires once vertical speed drops below about 0.5 m/s, and at a height of 1 it starts firing much sooner. Working out the stopping distance from 5.5 m/s under the weaker net deceleration is the next step.

I'm checking how the controller's line of acceptable vertical speed against height translates into real units, since the trajectory is roughly that the lander starts falling freely and only meets the line partway down. Converting the threshold to meters per second shows the needed deceleration shrinks as speed drops, so the weaker engine's net deceleration should be enough, though it's tight near the start.

I'm checking whether making the hover term respond more strongly to vertical speed would give a gentler descent near the ground, so the lander slows down sooner without the main engine being pushed too hard.

I'm checking how a gentler descent would work with the hover term at a higher velocity gain, and estimating that the lander would take roughly 250 steps to come down, which still fits within the episode limit. Once the legs touch, the controller only needs to damp vertical speed, and the lander should settle and go to sleep. I'm also noting that keeping the hover target proportional to horizontal offset keeps the lander high until it's centered over the pad.

I'm checking the sign convention for the angle: a positive angle tilts the lander left, which pushes it toward negative x, so a lander sitting right of the pad needs a positive target. I'm now looking at how the angle correction term turns into a firing decision for the orientation engines.

I'm settling on the clipped first-layer scale and checking how far tanh drifts from linear at the input extremes, since that decides whether the heuristic survives the network encoding.

I'm setting the first-layer unit that clips the angle target to about ±0.4, using a tanh of 0.5x plus vx, and checking how the |x| term for the hover target would need a second unit.

I'm trying to get |x| out of tanh units, since a product of x and tanh(kx) isn't available. A difference of two shifted tanh units, tanh(k(x−d)) − tanh(k(x+d)), gives a bump that's roughly flat near zero and fades outside |x|<d, so I'll check whether a scaled version of that can stand in for the absolute value.

I'm trying to get |x| out of the tanh units, since there's no direct way to build it. Two shifted tanh units, one with +x and one with -x, sum to something even in x that grows as |x| grows past a threshold, so I'll check whether a scaled version of that works for the hover target.

Checking the absolute-value stand-in: two shifted tanh units, one on +x and one on -x, sum to something even in x. Scaling that sum gives a hover target that tracks 0.55|x| reasonably well away from the pad.

Next I'm turning the hidden layer into a clipped angle target and a |x| stand-in, using the near-linear regime of tanh for the first layer. The second layer then has to pass the angle and hover terms through so the final logits stay linear in them.

I'm setting the first-layer angle unit to a saturating tanh of the angle target, so it stays near zero and clips at about ±0.4, and adding a second unit that passes the horizontal position through.

I'm setting the second first-layer unit to a scaled tanh of the vertical position and velocity, combining the height and descent-speed terms into a single near-linear signal. The compression at larger values is small enough that I'll accept the slight error near the top of the range.

I'm gating the leg-contact case so that once both legs touch, the angle target drops out and the hover term reduces to damping vertical speed.

I'm gating the leg-contact case with a separate unit that turns on once both legs touch, and using it to push the left and right orientation logits strongly negative so they stop firing.

I'm working out how the hover target behaves on contact: once the legs touch, the term pulling toward the pad's height should drop out, leaving only the vertical-speed damping.

I'm checking whether the main engine needs a gate on contact: the hover term could still push past the 0.05 threshold near the pad if the lander is offset, so an explicit override may be needed to stop the main engine from firing once it's down.

I'm weighing whether to cut the main engine on touchdown or keep a small hover correction, since a bounce could come back if it's cut too early. The hover target near the pad sits close to the 0.05 threshold, so I'm checking how much the contact case needs a separate adjustment to the main-engine logit.

I'm working through the ground case now: once the legs touch, the hover term could still come out slightly above the firing threshold for a small horizontal offset, so I'm planning to subtract a fixed amount from the main-engine logit on contact. I'm also checking whether the body height on touchdown stays close to zero, since the leg geometry shifts where the height reads as zero.

I'm checking whether the lander stays asleep once it's resting on its legs: with the action fixed at zero, side engines suppressed on contact, and the main engine only firing if the vertical speed drops below the threshold, it should settle.

I'm checking whether the main engine should stay off once the lander touches down, since the hover term could still edge past the firing threshold. I'm considering making the vertical-speed damping stronger so the main engine doesn't get starved during descents with angle corrections.

I'm checking whether the main engine's firing threshold still holds with a weaker engine, by testing how fast the lander would slide down if the vertical-speed gain stays at 0.5. Working through the numbers at the top of the pad, the steady descent speed comes out to roughly 7.5 m/s, which I need to compare against how quickly the lander can decelerate.

Checking whether the lander can survive a fast initial descent: the main engine would be outpaced at high speed, so it may overshoot and keep firing.

Checking the initial descent numbers: a lander starting high with a little downward speed would still be falling freely, since the hover term hasn't pushed the main engine past its threshold yet. Converting the units back to meters and m/s gives a line where the speed I'd need to brake against grows with height.

I'm working out the fall: setting the parabola of free fall against the descent line, which crosses at about 8 m up with roughly 6.5 m/s downward speed. At full thrust the stopping distance from there is about 5.15 m, so the lander would still have room to slow down before reaching the pad.

Checking the descent numbers from the top, the main engine would lag the descent line for a while, but at around 5 m up the lander's speed would match the line at about 4.2 m/s, and then it would have to keep braking against it.

I'm checking the landing numbers with the weaker engine: if the vertical-speed gain is 0.5, the lander tracks the descent line from about 5 m up and reaches touchdown at roughly -0.5 m/s. The tilt from the angle target eats into the thrust margin, but the heuristic should still handle it.

I'm weighing a larger vertical-speed gain, around 0.7 to 0.8, since that slows the descent a bit and gives the main engine more priority over the angle correction when falling. The extra damping should also help the hover settle instead of oscillating around the target height.

I'm checking whether the descent stays slow enough to avoid running past 1000 steps, estimating the time to reach the ground from the height-dependent descent rate.

I'm checking the step count: a descent at that rate should reach the ground in roughly 290 steps, plus some time for horizontal correction, which fits well under the limit. Horizontal convergence also looks reasonable, with the x-error decaying with about a 4-second time constant.

Next I'm zeroing out the weights in the network and setting up the specific units I need, which means wiring the second layer so it only takes input from my chosen first-layer units.

Zeroing every first-layer weight except the units I want, so the unused ones output exactly zero and stop affecting the second layer.

Zeroing out the remaining weights so the unused first-layer units output exactly zero, then setting the second-layer biases for the units I'm keeping.

I'm defining the first-layer units now: one for the angle target, one for the horizontal offset, one for the vertical part scaled down by five, one for the angle-rate part, and one for leg contact. I'm also checking that the tanh pre-activations stay small for the early high-angular-velocity states.

Still writing out the hidden layer weights...

I'm weighing whether the absolute-value bump on the horizontal offset can be folded into a single unit, since the hover term needs that nonlinearity before it combines with the vertical part. Because both sides pass through tanh at the same gain, comparing the two would stay monotonic, but the height term is currently spread across several units, which complicates the comparison.

Now I'm swapping the absolute-value bump for two tanh units on the raw horizontal offset, so the hover term can be built without spreading it across several units.

Still writing out the network's second layer: the heuristic units for the angle and hover terms, plus the leg-contact indicator.

Working out the ground-contact case now: the hover term on the ground is the horizontal part minus the height and vertical-speed parts, so I'll subtract a small offset of about 0.06 from the logit for the main-engine action so it only fires when the descent rate is genuinely negative.

Checking the ground-contact threshold now: with the hover offset of about 0.06 subtracted, the main engine only fires once the descent rate is clearly negative, roughly below -0.1 m/s near the center and closer to -0.14 m/s at x=0. I'm also deciding whether the leg-contact case should cut the side engines, which the heuristic already does.

Checking the direction convention for action 1: at zero angle, the side vector points left, so the impulse should push the lander to the left, applied at the right side above center, which gives a torque to work out next.

Checking the sign of the torque from the left-pushing side engine, it comes out counterclockwise, so action 1 increases the angle, which matches what the angle target asks for. The main engine's tilt also pushes the lander left when x is positive, and the velocity term adds to that, so the angle logic is consistent. I still need to account for the angular velocity observation, which is scaled by 0.4 and only enters the angle target as a correction term.

I'm checking the heuristic's sign conventions again: the angle target and the angular-velocity correction should both push toward action 3 when the lander is rotating counterclockwise. I'm also double-checking the absolute-value approximation for the horizontal term, which looks a bit off at x=0.1 and x=0.2.

I'm checking how the hover target depends on horizontal position: near the pad, the height target ends up lower, so the lander may descend sooner at around x≈0.2. I need to see whether the descent rate still lets it converge horizontally before it touches down.

I'm checking whether the lander can actually touch down: the firing threshold means the hover height settles around ht minus about 0.1, so it only lands once the horizontal offset term ht drops below roughly 0.1, which happens close to the pad.

I'm checking whether a steeper bump helps: at a multiplier of 0.4, the hover target near |x|≈0.2 comes out around 0.09, closer to the heuristic's 0.55|x| landing window, so the lander would touch down less loosely.

Checking the hover bump with a multiplier of 0.5 instead: at x=0.15 that gives about 0.064, which is close enough to the 0.1 touchdown threshold to let the lander settle near the pad.

I'm settling on a hover multiplier of 0.5, which keeps the touchdown window around |x|≈0.19 and keeps the ground offset c=0.06 enough to cover the horizontal term at that distance. I still need to check the off-center landing case at x≈0.3.

I'm settling on the ground-contact offset: going with c=0.08 instead of 0.06, since a bigger offset keeps the main engine from firing on landing and still leaves the touchdown speed around 0.3 m/s, which the leg springs can absorb.

Still sorting out the gains for the second layer: the first unit is going to be a tanh of a weighted mix of the angle and hover-term units, with the vertical part scaled by five so it can dominate the descent check.

Checking the hover term's coefficients now: half of the height target, split into two tanh units plus a constant, with the vertical-speed part coming from a separate unit, so I'm setting the biases on the two tanh units to -1 and working out what the output bias should be at x=0.

Setting the output bias for the main engine at 0.05 and leaving the other logit biases at zero. I'm also working out how the leg-contact gate should modify the logits for the side and main engines.

Now I'm filling in the first-layer weights for the position and velocity inputs, setting the x-coordinate row to use the two tanh units with coefficients 3 and -3 plus a small scale on the first column, and giving the height row a small negative weight on the vertical-speed unit.

Writing the second-layer weights now, filling in the coefficients for the hover-target unit and the vertical-speed unit.

Now I'm filling in the second-layer weights for the hover-target and vertical-speed units, plus the leg-contact unit, and setting the output biases.

Now I'm checking the start state numbers by hand: the first hidden unit comes out near 0.9, and the angle-correction unit is small, so I'm working through the vertical term next.

Checking the hover term at zero angle: the tanh pieces cancel out to about -0.277 for the vertical part, so there's no extra thrust pushing up and the angle and velocity logits pick action 1 to tilt the lander left against its drift.

I'm going back over the trace to pin down why the policy never commits to descent: it keeps the main engine firing around three-quarters of the time and hovers with almost no vertical speed. I'll describe the failure as a hover equilibrium it never escapes, rather than claim exactly which weights caused it, and note that the horizontal drift stalls between 0.35 and 0.7 instead of steering back to the pad.

