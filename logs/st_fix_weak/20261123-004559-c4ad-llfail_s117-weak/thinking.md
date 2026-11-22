I'm seeing that the policy hovers while firing the main engine about 73% of the time and slowly drifts upward, never descending. It also drifts sideways to x=0.76 and stays there, so it isn't heading toward the center or landing. I'm considering a hand-crafted controller as a simpler, more robust fix.

I'm sketching a hand-written heuristic landing controller inside the network to replace the learned policy. Its angle and hover targets would be computed linearly in the first layer, with the comparisons handled in a second layer and an argmax over four actions.

I'm estimating the lander's mass from its polygon area, which comes to about 4.8 units, to work out the main engine's acceleration for the weaker engine. I'm also checking whether the heuristic's absolute-value term for the hover target can be approximated with a couple of tanh units.

I'm working out the impulse per step from the main engine's power and the lander's mass, and comparing it against gravity's per-step pull to see the net upward acceleration.

I'm checking the engine's thrust-to-weight ratio with the weaker main engine: about 0.288 of upward impulse per step against gravity's 0.2, so it still has some margin. I'm also converting the observed vertical velocity into per-step units to see how much the policy's hover duty cycle shifts with the weaker engine.

I'm reconsidering why the policy fails: it may be firing the main engine too readily, with its main-engine output dominating many hidden units, so it keeps a slight upward drift instead of descending. The weaker engine shifts the balance as well, though it isn't obvious from the numbers which way, so I'll treat the exact cause as unresolved for now.

I'm deciding to replace the learned weights with a hand-built controller, and I'm wiring up a few hidden units to carry the main-engine decision so its output isn't left to drift.

I'm weighing how to keep the unused hidden units from interfering, and the cleanest route is to zero out their input weights and biases so they output nothing.

I'm zeroing out the unused hidden units' first-layer rows and bias so their outputs stay at zero, then wiring only the chosen units into the second layer. Their outgoing weights in the third layer get cleared too, so the leftover units can't affect the four action logits.

I'm encoding the decision as logits: action 2 wins when hover exceeds both the threshold and the absolute angle, and the other actions follow the sign of the angle error.

I'm realizing the logits can be linear in the angle and hover quantities, since the argmax over the four actions already reproduces the heuristic's comparisons. The only nonlinearities really needed are the absolute value in the hover target and the clipping, so the hidden layers mainly have to carry near-linear signals through small-scale tanh units.

I'm working out how to approximate the absolute value in the hover target, using a couple of tanh units on the hover input, since the rest of the controller can stay nearly linear.

I'm checking whether the absolute value in the hover target can be built from shifted tanh units, since an even function of x can be approximated by a bump around zero.

I'm trying to approximate the absolute value with a pair of shifted tanh units, since a bump-shaped even function might stand in for |x| near zero. I'm also weighing a simpler two-unit version, but it doesn't behave as an even function, so it won't work as is.

I'm checking whether a pair of shifted tanh units can give a soft, saturating version of |x|: their sum is even, sits at zero at the origin, and levels off at larger magnitudes. I'm wondering whether the chosen steepness and offset keep it close enough to |x| over the range the lander actually reaches, since horizontal drift rarely gets beyond about 0.5.

I'm checking whether the hover target really needs the absolute value, since a descent that ignores horizontal error could still land within the pad if the drift stays small. I'm also working out the descent timing from the observation scaling, where vy of -1 corresponds to about 7.5 m/s.

I'm noting that the lander's drift needs a horizontal correction, and without the hover target it would land well off the pad, so I still want a soft absolute value there. I'm planning to build that from a pair of shifted tanh units.

I'm settling on a soft absolute value for the hover target, built from a pair of shifted tanh units p and q whose sum is even and flattens out at larger horizontal offsets. I'm picking c=1 and k=2 for now, then scaling the result so it tracks |x| over the range the lander actually drifts through.

I'm checking the soft absolute value numerically: evaluating the shifted-tanh pair at a few small horizontal offsets, x = 0.1 through 0.3, to see how closely it tracks |x| before I commit to that scaling.

I'm testing a smaller offset, c=0.5 with k=3, to see whether the shifted-tanh pair tracks |x| more closely near zero.

I'm checking the soft absolute value at a few more points and finding it is quadratic near zero and then saturates, so it's not truly linear. I'll accept that shape, since the exact form of the hover target matters less than keeping the horizontal correction stable.

I'm checking that the clipped angle target, 0.5x + vx, stays within ±0.4 by squashing it through a tanh unit.

I'm clipping the angle target to ±0.4 with a tanh unit, so it becomes 0.4·tanh(1.25x + 2.5vx). Next I'm handling leg contact, where the side engines should go quiet and the main engine should only fire to stop a downward bounce, and I'm working out how to suppress the side-engine logits in that case.

I'm suppressing the main engine's logit during leg contact so it only fires to stop a downward bounce, and I'm checking that the hover term stays near zero once the lander is on the pad.

I'm working out whether the leg-contact case can just subtract a fixed amount from the hover term, since on the ground the y observation is probably near zero or slightly negative.

Now I'm checking whether the main engine's reduced strength still lets the heuristic land, since the heuristic's results with full thrust are already in hand.

I'm working out how the main engine's weaker thrust changes the descent: the hover term only fires the engine once vertical speed drops below the target, so the lander falls freely for a while before braking. I'm comparing the braking deceleration against free-fall in the observation units to check whether it can still stop in time.

I'm checking the braking numbers: a main-engine impulse of about 1.387 N·s on a roughly 4.8 kg lander gives about 0.29 m/s per step, so the net upward deceleration works out to roughly 4.4 m/s² against gravity.

I'm working out the braking numbers: free-fall and main-engine deceleration against the descent target, to see whether the lander can still stop in time.

I'm estimating the braking budget from here: with the main engine firing, net deceleration is only about 0.59 m/s per second in observation units, so the lander can only track a descent target when its vertical speed is under roughly 0.5. Faster than that, it will overshoot the target and have to brake continuously, and I want to check whether that still leaves enough room to stop before the ground.

I'm working through the free-fall phase: starting from y=1.4 with vy=-0.5, the lander won't fire until its speed exceeds the target descent rate, so I'm modeling the fall as a continuous system to find when braking kicks in.

Checking the braking budget now: if the lander falls freely until it reaches about τ≈0.45 s, its speed is roughly -1.1 and its height around 1.0. At that point the engine is firing continuously, and the stopping distance at that speed is larger than the height left above the pad.

I'm checking whether a landing at about 3 m/s would survive, since the standard heuristic usually touches down near -0.1 to -0.2 in observation units. The legs are fairly weak springs, so a body impact at that speed seems possible, which would end the episode as a crash.

I'm setting the target descent rate to scale with height and cap it at a gentler value so the lander can still brake before touchdown.

I'm setting the target descent rate to half the height above the pad plus a small offset, with the hover term weighted so the main engine's threshold sits at a similar scale to the heuristic's. I'll re-run the worst-case starting conditions, from height 1.4 with downward velocity, to see whether this gentler profile still stops the lander before touchdown.

I'm checking the free-fall phase with a gentler target, v = -0.5y - 0.1, and find the lander starts braking after about 0.18 s, at a speed of roughly -0.74 and a height near 1.28. From there the required braking is about 0.42 per second, which is within the weaker engine's limit of about 0.59, so it should still be able to track the descent.

I'm settling the gentler descent profile, with the lander easing toward the ground and reaching about 0.75 m/s at touchdown. By my estimate that takes roughly 180 steps, well under the episode limit, and the horizontal correction can still bring it to the pad.

Now I'm working out the horizontal angle target, using the same 0.5 weight on the position error and checking how the derivative term affects it.

I'm going through the heuristic's angle and hover targets, with the angle target clipped to ±0.4 and the side and main engine decisions driven by the angle and hover terms. I'm also checking how the leg-contact case zeroes the angle term and leaves only a damping correction on the hover term.

I'm checking the sign convention for the angle target and how the side engine responds to it, then noting that the weaker engine leaves less room for horizontal correction. I'm also adjusting the hover term so its weight on altitude is halved and the descent target becomes half the height above the pad, minus a small offset.

I'm checking whether the equilibrium height stays safe when the lander drifts off the pad, since off-pad terrain could sit near the hover point. The original heuristic has the same exposure and still lands most of the time, so I'm weighing that against the gentler descent I've set up.

I'm adjusting the hover term so the threshold stays fixed but shifting the height target, and I'm testing a version with the height offset raised by 0.1 so the equilibrium sits near zero at the center.

I'm checking whether a touchdown at about -0.05 in observation units holds up, and the slower descent should take roughly 240 steps, which is fine. The open question is the off-pad case: if the lander lands with |x| above about 0.18 and the terrain is uneven, the hover term may not shut off cleanly.

I'm checking whether resting on the pad still keeps the hover term below its threshold. The leg geometry means the body center sits slightly above the ground when landed, so I'm estimating that resting height to see if the lander can settle without firing again.

I'm now considering whether resting contact should zero out the main engine's hover term, by subtracting a fixed amount from the hover target when the legs touch. That way the lander won't keep firing on the ground, even if the body center sits slightly above zero.

I'm adding the leg-contact signal into the hover term so it pulls the target down when the lander is resting on the ground, and I'm wondering whether the side logits need a similar legs input routed through a hidden unit.

I'm checking the main engine's firing threshold against the side engine's angle term, and noting that if the lander is tilted on the ground, the side logits get suppressed, so the main engine fires whenever the hover term clears its threshold. I'm also considering whether the angle target should be computed from the tanh of the position and velocity terms, and how the weaker main engine affects how much horizontal translation I can count on.

I'm laying out the network units now, starting with a tanh unit for the angle term that combines the linear angle and angular-velocity parts, and a separate tanh unit for the horizontal position and velocity.

I'm setting up the second layer of the network now, with units that combine the angle, horizontal, and hover terms and the leg-contact signal.

Still writing the network's second layer...

Still writing the network's second layer...

Still writing the network's second layer...

Still writing the network's weights and output layer...

Still setting up the first layer's weights, with the unused units zeroed out and the second layer's connections to the first five units laid out.

Still setting up the first-layer weights...

Still setting up the weights for the side-engine logits and checking the sign convention against the heuristic.

Still checking how the hover term's tanh nonlinearity affects the overall range of the main-engine comparison.

I'm checking the resting case now: at touchdown the body sits a little below the pad's target height, so the hover term should still come out under its threshold once the legs register contact.

Still working through the hover term's threshold, checking that the leg contact keeps the main engine quiet once the lander rests on the ground.

I'm checking the equilibrium height off the pad, roughly 1.4 m above pad level at x≈0.5, against the smoothed terrain near chunk 7, which sits about 1 m above the pad.

I'm checking whether the hover height is safe for terrain off the pad: the current setup would leave the legs about 1.4 m above pad level at x≈0.5, where the ground could rise to around 2 m. I'm considering raising the hover target's base offset from 0.1 to 0.2 to add clearance.

I'm working out the hover height as a function of horizontal position, trying a larger coefficient so the equilibrium stays clear of the off-pad terrain while still letting the lander touch down near the center.

Still working out the hover coefficient, weighing a heavier term on the horizontal position so the equilibrium height clears the off-pad terrain.

I'm checking the main engine's firing once a leg touches, since the leg term should pull the hover target down enough to keep it quiet on the ground.

I'm working out why the policy never descends: it keeps vertical speed slightly positive and fires the main engine about 73% of the time, so it hovers and climbs instead of landing. Early on it also let horizontal speed carry it to x≈0.76 without steering back.

Now I'm writing out the first-layer weights row by row: the x, y, velocity, angle, and leg-contact inputs each feed the hidden units I've chosen.

Still writing the weight matrices for the third layer.

Still working out the first-layer weights and the second-layer sums, checking that the scaling for the side-engine and main-engine logits comes out right.

Still setting up the weight matrices, checking the scaling on the hover term and the leg-contact correction.

