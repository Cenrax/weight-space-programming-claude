I'm going to hand-write the policy as a controller over hidden units, mirroring the gymnasium heuristic lander since I can't test anything. The heuristic starts by computing a target angle from the lander's angle and horizontal velocity, then clamps it to a small range.

I'm checking the heuristic's hover and angle corrections, including the override when the legs touch ground, and then estimating whether the weaker main engine still produces enough thrust to beat gravity. I'm working through the lander's mass from its polygon area and leg boxes to compare against the engine's impulse.

I'm working through the engine numbers: the weaker main engine gives about 1.4 times thrust relative to weight, so it can still hover with a smaller margin.

Working through the numbers in observation units, the engine's per-step vertical speed change works out to about +0.012 net after gravity. The current policy seems to sit near hover, with the main engine firing roughly 72% of the time to balance gravity.

Now I'm deciding how the network should handle the hover-versus-tilt choice, since the heuristic's branch logic is the tricky part to encode in a fixed set of layers.

I'm turning the heuristic into four logits: hover_todo for the main engine, angle_todo for the right-side thruster, its negation for the left, and a constant 0.05 for doing nothing. The argmax then picks the main engine only when hover_todo is the largest and above the threshold, which matches the heuristic except where ties or the precedence order differ.

I'm checking that the argmax over the four logits reproduces the heuristic's precedence, including the case where the hover logit is at most the threshold and the angle is negative, and finding that it does.

I'm using a tanh unit to approximate the clipped angle target, since tanh saturates and gives a smooth version of the ±0.4 clamp. That means the angle target is 0.4 times a single hidden unit on 0.5x plus vx.

I'm approximating the absolute value of x, which the tanh units can't express directly, by pairing two offset units, and I'm still working out how to fold the hover term into that.

I'm trying to approximate the absolute value of x with tanh units, using a pair of offset units whose difference forms a bump around zero, and I'm checking whether dropping the hover-height term would let the lander land outside the pad.

I'm looking at whether a sum of two offset tanh units can stand in for |x|, with the dip around zero and the saturation at large |x|.

I'm trying to approximate the |x| term with a negative bump from a pair of offset tanh units, checking its values near zero and at the pad edges to see how closely it tracks 0.275|x|.

I'm fitting the |x| term as a constant plus a scaled bump built from two offset tanh units, which gives about 0.325 minus 0.213 times that bump. The fit tracks 0.275|x| reasonably well at 0.25, 0.5 and 1. The rest of the plan is to keep the first layer's features nonlinear and let the second layer pass the linear terms through.

I'm weighing how to keep the logits monotone after the tanh layer, since comparing tanh(s·hover) against tanh(s·|angle|) only preserves the argmax ordering when both share the same scale.

I'm checking whether the layer 2 tanh units can be saturating, since comparing tanh(s·hover) against tanh(s·angle) preserves the argmax ordering for any scale s. The main thing left is that layer 1 needs to keep its features linear in the inputs, so I'm considering how large the vertical speed and height values can get before the small-scale assumption breaks down.

I'm setting up two more first-layer features: one that combines the height and vertical speed terms into a single hover signal, and one that mixes the angle and angular velocity. I'm also defining the pair of offset tanh units that approximate the absolute value of x.

I'm writing the absolute-value term as a constant plus two shifted tanh units, and I'm folding in the hover and angle terms as linear sums. Next I'm handling the leg-contact case, where the angle target should drop to zero and the hover term reduces to the vertical speed alone, but a tanh gate only saturates rather than zeroing out exactly.

I'm considering how to make the leg-contact case work: one option is a gate that boosts the do-nothing logit when the legs touch, but the main engine would still need to win when the landing speed is high. Firing the main engine after touchdown might soften a moderate impact, so a pure do-nothing rule may be too simple, especially if one leg touches while the lander is still tilted.

Next I'm handling the leg-contact case with a gate: a layer-2 unit that turns on whenever either leg touches, which pushes the two side-engine logits down by a fixed margin so they can't win. The hover term there reduces to just the vertical speed.

I'm checking whether the hover term needs gating at leg contact: with the lander resting, y is about zero, so the hover logit is roughly -0.5·vy plus a small |x| contribution, which is close to what it already is, so I'll leave that unit ungated.

I'm checking the hover estimate near the pad, where the |x| fit gives about 0.022 and the threshold is 0.05, so the main engine stays off at rest. Far from the pad that estimate climbs past the threshold, so I'm considering a leg-contact term that suppresses the main engine's logit as well.

I'm considering a softer gate instead: offsetting the hover pre-activation by a fixed amount whenever the legs touch, so the main engine stops firing after contact.

I'm putting the leg contact into the first-layer feature P, so that touching the ground lowers the hover estimate by about 0.2 on both legs. With the pad-center estimate at 0.022, the main engine then only fires on a hard landing, roughly when the vertical speed drops below -0.36.

I'm checking the leg-contact offset on the hover term: a 0.05 penalty per leg, so touching down with one leg barely changes the result, while resting with both legs down pushes it well below the threshold.

I'm settling on how the leg contact should feed into the hover estimate: a small penalty of about 0.05 per leg, so resting on the pad keeps the main engine off. I'm also adding a gate unit that pushes both side-engine logits down whenever either leg touches the ground, leaving the uncorrected tilt case as the heuristic does.

Now I'm weighing whether to adjust the gains, since the side engine's margin is only about half the main engine's. The heuristic fires the main engine whenever the hover target sits above the current height, so the descent speed ends up tied to the height above the pad.

I'm working out the braking requirement: if the descent speed tracks height, the lander needs a deceleration of about 1.27 times its height in world units, which at five meters comes to roughly 6.3 m/s².

Now I'm checking the main engine's thrust numbers, since the impulse depends on the nozzle geometry and the throttle setting.

Now I'm checking the main engine's impulse: the nozzle geometry gives about 1.39 per step at the lower throttle, and dividing by the lander's roughly 4.96 mass yields about 0.28 m/s per step, or roughly 14 m/s² against gravity's 10.

Checking the main engine's braking against the descent target: if the lander has to shed speed in proportion to its height, the weaker engine's net deceleration of about 4 m/s² can't keep up with the required profile from high up, so it will fall too fast at first and only catch the target at lower heights.

I'm working through a rough simulation of the heuristic's descent: starting from about 9.3 m with the worst-case downward speed, the target velocity comes out near -11 m/s, so the lander is still in free fall with no engine firing until its speed catches up with that target.

I'm checking the stopping distance at that point: falling at about 8.3 m/s from roughly 6.7 m, a 4 m/s² burn needs about 8.6 m to stop, so the weaker engine would crash where the original 7.5 m/s² burn needs only about 4.6 m.

I'm now picking a descent profile that a weaker 4 m/s² net deceleration can actually follow, so I'm choosing a linear target in height with a margin for the bang-bang thresholds.

I'm setting the descent target as a ratio of the hover gain to the velocity gain, which turns into a linear relation between vertical speed and height. Converting that into world units, the threshold for firing the main engine depends on that ratio, so I'm picking the gain to keep the weaker engine able to intercept.

I'm working out the descent target as a ratio of the hover gain to the velocity gain, and checking whether a gain of 0.5 with a touchdown speed of about 0.75 m/s gives an intercept that the weaker engine can follow.

I'm estimating where the legs touch the ground: their bottoms sit about 26/30 below the lander's center, which puts contact near y ≈ -0.04 in observation units, so at rest the hover term picks up a small positive offset of about +0.02.

Working the intercept out with the gain at 0.5: solving the quadratic puts the crossover near 8.6 m, where the descent speed is about 5.6 m/s. The engine's 4 m/s² net deceleration only just covers the required 3.1 m/s², so the margin is thin but it holds.

I'm checking how the argmax choice affects deceleration: the main engine only fires when the hover term wins, so braking happens only then. As the lander drops, the required deceleration shrinks with the speed, and the time to reach the pad works out to about 3.6 seconds, roughly 180 steps, before any horizontal correction.

I'm settling on a gain ratio of 0.4 instead, which gives a descent target with a bit more room for the weaker engine: the intercept lands near 9 m with a downward speed around 4.8 m/s, needing only about 2.2 m/s² of braking. The descent to the pad would take roughly four seconds.

I'm considering whether the hover term's height pull should be stepped back so the main engine's choice in each step isn't skewed. I'm also weighing that if I lower the touchdown speed by raising the velocity gain and dropping the height gain, the main engine's priority over the side engines shifts, since the hover term's scale would no longer match the angle term's.

I'm weighing whether to keep the velocity gain at 0.5 and drop the height gain to 0.2, which makes the descent target gentler. The tradeoff is that doubling the velocity gain would push the main engine's priority above the attitude correction, so I'm leaning toward leaving it as is. With the smaller height gain, the position error contributes less to the hover term, and the horizontal drift term from the heuristic is the part I still need to check.

Writing the angle control code...

Still writing the controller logic...

Still writing the angle clipping logic...

Still working out the tanh soft clip on the angle target and whether it stays close to the plain linear clip near zero.

Now I'm setting up the network so only the hover, tilt, and ground-contact units carry signal: the unused hidden units get zeroed out of the output path, and I need to make sure the remaining weights don't leak in from the others.

Zeroing out the first-layer units that aren't in use, so their outputs are zero and their outgoing weights stop mattering.

Still writing the network weights...

Still writing the first-layer weights...

Still writing the network weights for the lander controller...

Still writing the network weights for the second layer...

Still working out the hover preactivation, scaling the hover term and the gap between the two ground-contact units into the first output unit.

Still working out the hover weights in the second layer, with the hover term's coefficient scaled to match the earlier fit, and checking the sign of the ground-contact gap at zero.

Still writing the network weights for the second layer...

Still writing the network weights for the third layer...

Still writing the weight matrices for the remaining columns...

Still writing the network weights...

Still working out the bias and sign checks on the hover and angle terms.

Checking the early descent next: at this height and speed the hover term comes out slightly negative, so the main engine stays off and the lander keeps falling.

Still checking the horizontal sign convention, working out which way a positive target angle tilts the lander.

Checking the horizontal tilt sign again and whether the angle term still dominates the main engine choice, since the angular velocity scale is the part I'm least sure of.

Checking the touchdown speed now: near the ground the descent target works out to roughly a downward velocity of 0.1 in observation units, about 0.75 m/s, so the bang-bang control should settle there.

The hover target and touchdown speed both look safe, and the main engine should chatter without trouble since nothing adds hysteresis. I'm also checking that the horizontal correction finishes at altitude well inside the step limit.

Checking the initial horizontal velocity against the observation scale, I find the trace's 0.578 matches roughly 2.9 m/s, so the angle target saturating near 0.3 should brake it within the allowed steps.

Now I'm checking the free-fall phase too, where attitude control should still run since the hover term stays under the threshold. I'm also starting to work out why the original network keeps the main engine firing near y≈0.95, which seems tied to a vertical-velocity threshold that sits too close to zero at that height.

Now I'm looking at why the original network keeps the main engine firing near the top of the screen: its vertical-velocity units drive the main-engine output whenever vy is near zero, and its height dependence is weak. So it settles into a velocity-hold pattern that never commits to a descent.

Still writing the first-layer weight rows...

Still writing the network weight rows...

Still writing the network weight rows...

Still checking the tanh fit near x=0 and x=1, working through the small residuals.

Still writing the weight rows for the network...

Still writing the first-layer weight rows...

Still writing the network weight rows...

Still filling in the remaining weight rows for the third layer...

