The policy is firing the main engine about 72% of the time and holds altitude around y≈1.0–1.3 while drifting toward x≈0.7. It's actually climbing slowly, so the main engine looks overused. I'm considering replacing the network with a hand-

Since the current rewritten thinking already describes the controller design and the code is continuing, I'll keep this short.

Still writing the heuristic controller...

Working out the lander's mass from its polygon and legs, then comparing the per-step velocity change from the weaker main engine against gravity.

Checking the lander's mass and engine impulse against gravity suggests the weaker main engine still has enough thrust to hover and land, so the heuristic controller should still work, perhaps with slightly more aggressive hover. Fixing the existing network is another option, since the trace shows it rising slowly with the main engine apparently overused, though it's unclear whether the bias is the cause.

Still working on the hand-designed controller, starting with the angle target from the horizontal position and velocity.

Still working out the hover-versus-tilt logic, and how to approximate the absolute value of x with the network's hidden units.

Still working out how to approximate the absolute value of x with the network's hidden units.

Estimating the impulse from a single first step: a force of 1000 over 1/50 s gives about 20 units of momentum, so roughly 4 units/s of velocity on a lander of mass around 5. Even a small initial push makes the horizontal velocity large in observation units, which is why the drift has to be handled early.

Still working out how to approximate the absolute value of x in the hover target.

Still working out how to approximate |x| in the hover target, using a sum of shifted tanh ramps.

Still working out how to approximate |x| in the hover target, this time with a valley-shaped function built from shifted tanh ramps.

Still working out the valley-shaped approximation of |x|, checking the bump values at a few points to see how well a shifted tanh pair tracks the target 0.55|x|.

Checking whether the valley approximation of |x| holds up at the center and the edges, since a shifted tanh pair only roughly matches 0.55|x|.

Still working out the hover-versus-descent targets for the heuristic, and how the leg contact should gate the side engines and hover term once the lander touches down.

Still working out how the target altitude shrinks with height, and how fast the lander has to brake to follow it.

Now I'm working out how far the lander falls before it starts braking, using the target descent line against its current height and speed.

Checking the stopping distance against the descent line: braking at the net 4.4 rate from that speed would just barely stop the lander above the pad, so the margin looks very thin.

Checking the stopping distance against the descent line still, and it looks marginal: the lander could just about stop above the pad if it brakes at full strength, and a stronger initial downward speed would make it worse.

Still working out the descent profile, this time making the target speed a fixed fraction of height so the braking stays within what the weaker engine can manage.

Still working out the descent target, trying a velocity line that scales with height so the braking stays within the weaker engine's reach.

Next I'm checking whether a descent target of half the height still lets the weaker engine brake in time, using a faster damping term to keep the speed in check.

Checking the descent target at k=0.5: a fall of about 9 units with a speed of -4.5 still leaves 2.3 units of stopping room against the 4.4 braking, and the speed-proportional term should keep it within reach. I also need to make sure the hover rule doesn't fire while the lander is still climbing fast.

Checking the descent target with a slope of about 0.56 and a damping term of 1.0: the braking needed near the top is roughly 2.85, which is within the weaker engine's reach, and the touchdown speed should stay around -0.4 to -0.6 in observation units.

I'm making leg contact strongly favor the no-op action so the lander settles instead of bouncing. The open worry is landing outside the pad: at x=0.2 the hover target only drops to around 0.05–0.11, so the lander could reach low altitude before the horizontal correction finishes.

Still working out the network design, and planning to approximate each hidden unit as a nearly linear function by scaling its pre-activation down so the tanh stays in its linear range.

Still working out the first layer, scaling each pre-activation so the tanh stays nearly linear and the angle target can be built from it.

Still writing the first-layer units, approximating the angle target and the valley-shaped hover target with scaled tanh units.

Still working out the second layer, combining the valley term and the scaled tanh units into the angle and hover targets.

Still writing the gating units: the comparisons of hover against angle and against the negated angle, plus the threshold checks, each sharpened with a large gain so they act like switches.

Still writing the gating logits, and checking that the main engine wins whenever all three conditions hold, while the side engines take over when they don't.

Still writing the leg-contact term as a tanh unit that feeds a strong bonus into the no-op logit.

Still working out the gain for the layer-2 switch units, weighing whether a gain around 40 keeps the threshold differences sharp enough without blowing up the weights.

Still writing the layer-1 units: the half-scaled tanh for the hover-target terms keeps their sign and threshold behavior intact, and the compression stays within a few percent near the decision boundary.

Working out how to set the network's weights for the gating, which means checking whether zeroing the unused units can be done row by row or has to be done column by column.

Now I'm planning to zero out the first-layer weights for every unit except the ones I'm using, so the unused hidden units output nothing and don't interfere with the gating.

Now I'm zeroing out the first-layer weights for the units I'm not using, then setting the bias vector so those units stay silent.

Still writing the first-layer units, setting up the angle and hover terms as scaled tanh units with the leg-contact unit last.

Still writing the hover target as a combination of the first-layer units, and checking it vanishes at the center position.

Now I'm checking the sign convention for the angle target: positive angles tilt the lander counterclockwise, and the main engine's thrust then pushes it left, which is the correction needed when it sits right of the pad.

Still writing the second-layer gates, defining each one as a tanh of a scaled difference between the hover and angle targets.

Still writing the gating units' weights, with the second-layer switches built from the hover and angle targets at a gain of 20.

Still working out the weight values, checking that the scaled hover and angle terms come out at about 6.5 and 5.5 with gain 20.

Still writing the output logits and the weight matrix for the third layer.

Still writing the output logits, with the legs term given a large weight so it dominates the no-op choice.

Still working out the gating logits, and checking how the hover and angle terms combine at the threshold. Next I want to see how fast the lander descends near the ground with the reduced vertical gain.

Checking the time budget now: the descent should take around seven seconds, roughly 350 steps, before the lander reaches the ground and the rest of the landing still has to be confirmed.

Checking the time budget for the descent and the sleep behavior once the legs touch down.

Checking the heuristic's sign: positive x with vx pushed toward zero makes the lander tilt counterclockwise, and the thrust then pushes it left. Tracking the horizontal velocity target puts the time constant near four seconds, so the drift back toward the pad is slow but should still settle.

Checking the steady descent: with the vertical gain at about -0.5 and the altitude term at about -0.25, the lander should settle along a line toward the pad. Even tilted, the main engine's vertical component stays above the weight, so it can still hold.

Looking at the trace, the network fires the main engine about 73% of the time while the lander climbs slowly and hovers around y≈1–1.3, never coming down. My guess is that the output layer favors the main engine, since its bias is the largest and many hidden units feed it positively, so the policy learned to hover rather than descend.

Still writing the first-layer weights, setting the x and y rows so the horizontal and altitude terms feed the right units.

Still writing the second-layer weights, filling in the remaining first-layer rows and the gain-20 switch units.

Still writing the layer-3 weights, setting rows 0 through 5 and the output bias.

Checking the gating with a soft-AND: if the three conditions each sit around 0.5, the main-engine logit drops below zero, so the switch only fires with all three firmly on.

Checking the landing-pad contact: once the legs rest on the helipad, the altitude reading should sit at its baseline, so I'm verifying the touchdown offset in the observation formula.

Now I'm settling the leg-contact offset: the legs hang below the lander body, so once they rest on the pad the altitude reading should sit near zero or just below it.

