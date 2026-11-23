The main engine is firing about 58% of the time and the lander never descends to land. It hovers at around y 0.7 to 1.1 and drifts toward x 0.66, away from the pad. Since the weaker engine needs more main thrust just to hold altitude, I'm considering replacing the network with a hand-designed controller in the hidden units.

Still writing the heuristic controller code...

I'm checking the lander's mass and thrust numbers to see whether a 10.4 engine can still lift it. Working through the impulse per step against gravity, it comes out around 1.4 times the weight, so the lander should still be flyable.

Now I'm checking how the hover rate would change the descent, with the weaker engine putting about 0.08 m/s of net upward push per step.

Now I'm working out the descent math: the controller only fires once the lander's vertical speed passes a threshold, and I'm checking how far the weaker engine can brake from a given speed.

Now I'm checking the descent against braking: the target speed comes out near 1.1 times the height, and I want to see whether the weaker engine can still stop the lander from the starting height of about 9.3 metres.

Checking the threshold numbers now: I'm trying a few lander heights to see whether the weaker engine can still brake the descent.

Now I'm checking the descent against the weaker engine's braking. At about 7.3 metres up with roughly 7.5 m/s of fall speed, the full braking force would just barely stop the lander in time.

I'm going to design my own descent controller with a gentler gain instead of the stock heuristic, since its braking margin looks too tight with the weaker engine. Landing at around -1 to -2 m/s should be survivable, and I still need the lander to come to rest well before the step limit.

Now I'm deciding how the hidden layers should handle the landing logic: once the legs touch, the controller should just output no thrust, since any engine firing would keep the body awake.

Still writing the controller code...

Now I'm figuring the descent controller's approach: it would need a way to slow down when the lander is far from the pad, and I'm leaning toward skipping that. The lander starts near the center, but with up to 4 m/s of sideways velocity, so the controller has to tilt to cancel it, aiming the angle at a mix of horizontal position and horizontal speed, clipped at 0.4 rad. Tilting toward the direction of motion should push the thrust back against the drift.

Now I'm laying out the angle target: it'll be the horizontal position plus horizontal speed, clipped at 0.4 rad, so the tilt pushes back against the drift. With the weaker engine's thrust, that braking direction is what needs to hold.

Now I'm working out the angle command: the target tilt is the horizontal position plus horizontal speed, clipped to ±0.4 rad, and the side engines fire to close the gap between that target and the current angle. I'm checking which orientation engine pushes in which direction, since the sign has to be right for the correction to work.

Now I'm checking the angle direction: a positive angle comes from firing the left engine, so the angle target and the side-engine choice have to match. For the hover part, the target height scales with how far the lander is from the center, and the main engine should fire when the descent speed falls too far below that target.

Now I'm switching the descent target to scale with height, so the lander's speed tracks the height through a gain of about 0.5. That gives a decay rate near 0.56 per second, which the weaker engine can handle.

I'm settling the descent target: the speed should fall off with height, plus a small constant offset, so the lander touches down at roughly 0.75 m/s.

Now I'm checking the timing: from about 9 metres up, the descent should take roughly 3.6 seconds, around 180 steps. Hovering when far to the side keeps the lander up until it's closer to centre. The open question is that the main engine only fires when its hover command beats the angle correction, so the angle error could starve it. I'm considering scaling the hover command up so the two are comparable.

Now I'm settling on gains of 0.5 and 1.0 so the descent speed stays slow enough near the ground. That puts the landing speed near 0.375 m/s and the descent at about 4.75 seconds from 9 metres. The side-engine torque sign is only approximate, so I'll keep that in mind. Next I'm figuring out how to encode the main-versus-side choice as a piecewise argmax over the logits.

Now I'm treating the logits as piecewise-linear in the hover and angle quantities: a fixed threshold for the main engine, the hover difference for the main engine, and the angle difference plus its negation for the two side engines, so the argmax reproduces the heuristic's choice.

Now I'm planning to zero out every hidden unit except a few dedicated ones, so the output logits are just the threshold, the hover difference, and the angle difference.

Still writing out the weight edits: each hidden unit I reuse needs its incoming weights from the first layer zeroed except for the chosen inputs, which means touching many individual entries.

Still working out how to zero out the unused hidden weights, and whether it's cleaner to rewrite the whole second layer or just the few columns I need.

Still writing the weight edits for the clipped angle target.

Still writing the weight edits for the clipped angle term.

Still working out the tanh approximation for the angle term, and whether keeping the linear regime matters more than matching the clip exactly.

Now I'm working out the legs-contact case: once either leg touches, I'd zero out the engine logits so the lander cuts its thrust, though I'm wondering whether that could tip it over if it lands at speed or at an angle.

Now I'm thinking about the leg-contact case: once a leg touches, I'd suppress the side engines and the main engine too, so that nothing fires and the lander settles, since the heuristic's cushioning on contact isn't really needed. Next is handling the absolute value of x, which the network can't take directly, so I'm looking at whether a pair of tanh units can give an even function in its place.

Now I'm looking at replacing the absolute value of x with an even function built from tanh units: a pair of tanh terms around a shifted center gives a hump that peaks at zero and falls off with distance. Its curvature near zero is quadratic rather than a true absolute value, which should be fine for a hover target.

Now I'm weighing whether to drop the absolute value and target zero horizontal offset instead, since the angle controller already pulls x back toward the pad through its 0.5x term, though the descent might start before the drift is fully killed.

Now I'm thinking about whether the absolute value can be built from tanh units: two units, one shifted left and one shifted right, combine into an even, bump-shaped function that peaks at zero. That only approximates |x| near zero and saturates further out, but it might be enough for the hover target.

Now I'm checking a smooth stand-in for |x|: a shifted tanh pair, 2·tanh(1) − tanh(1+2x) − tanh(1−2x), which is zero at the center and grows with distance from the pad.

Now I'm checking the absolute-value stand-in at a few sample points: the tanh pair gives roughly 0.05 at x=0.2, 0.19 at 0.4, and about 0.65 at x=1, against a target of 0.55|x|, so it tracks the target closely enough that the hover term can stay as it is.

Now I'm setting the hover-distance term to tanh-based form, so it's 0.5 times a bump built from the shifted tanh units p and q. Next I'll need a linear unit for the combined vertical terms, since the network can't use them directly.

Still working out the absolute-value stand-in, and how the hover-target term's linear unit is affected when its argument gets compressed by tanh near the threshold.

Now I'm writing out the leg-contact gate: a separate unit that fires once either leg touches, which I'd feed into the second layer so the engines go quiet on landing.

I'm wrapping up the leg-contact case: if a leg touches, I'd push logits 1 through 3 down by about 5 so the engines go quiet and the lander settles at action 0. Normal logit magnitudes stay under about 2, so this gate only takes effect on contact.

Still working out the sleep behaviour of the leg motors, and whether they keep the body awake after landing.

Now I'm settling the gain for the angle term at 1, so its output is just tanh of the angle difference.

Now I'm checking whether the main engine fires in the right cases at the start of a descent, since the angle term may dominate the hover term when the lander is still tilted and moving sideways.

Now I'm weighing whether to scale the gains: with K1 at 0.75 and K2 at 1.5, the target descent rate stays the same, but the speed error contributes more strongly, so the main engine should fire sooner when the lander is falling too fast.

Still checking the speed gain: with K1 at 0.75 and K2 at 1.5, the target descent rate stays about the same, so I'll keep that scaling in mind for the main engine.

Still working out the saturation range for the vertical input, and whether c3 = 0.5 keeps the tanh compression small enough near the hover threshold.

Now I'm checking the angle controller against the weaker main engine at a tilt of 0.4 rad, to see whether lateral control can keep up while the lander is also holding altitude.

Now I'm checking the vertical dynamics with the weaker engine: firing nets a small upward change per step, while not firing drops the speed noticeably, so the bang-bang control oscillates only slightly around the target descent rate. Starting from the top, the lander free-falls until its descent rate reaches the target, which at around 1.4 is roughly 5.5 m/s.

Now I'm working through the free-fall phase in metric units: the target descent speed is about 0.5625 times the height plus 0.25 m/s, and I'm checking where a fall from the starting height meets that target speed at the worst-case initial downward velocity of 4 m/s.

Now I'm checking whether the free-fall crossing holds: the fall from 8.6 with a speed near 5.1 m/s still leaves plenty of stopping room. The open question is whether the angle term wins over the hover term early on, since a large initial sideways speed could make the tilt error dominate before the descent speed builds up.

Still checking the angle term's sign with the derivative of the tilt, and whether the side engine can keep up when the lander is also holding altitude.

Now I'm assigning the first-layer units: the next one is a tanh of a linear mix of x and vx, and I'm working out which existing weights get overwritten.

Now I'm assigning the remaining first-layer weights: the fifth unit takes a tanh of the scaled height and vertical speed, and the leg-contact unit is next.

Still writing the network weights...

Still writing the network weights...

Now I'm setting the output-layer weights for the last few units, so that the side-engine and main-engine logits each pick up the right combination of the gate terms.

Still working out the remaining first-layer weights, writing out the rows for the leg and angle units and zeroing the leftover entries so no stray values carry over.

Now I'm checking how the hover-target term behaves near the ground at a horizontal offset of about 0.3, which works out to a hover height of roughly 0.74 m, and whether lateral control will pull the lander back toward the pad from there.

Still checking how the leg-contact case and the leg geometry line up with the landing height.

Checking the edge case where the legs touch the ground at a slightly negative height, since the target descent would then flip sign and the hover term might keep the engines firing even though the leg gate should already be shutting them off.

Now I'm looking at why the policy hovers instead of descending: it fires the main engine about 58% of the time, the vertical speed stays near zero, and it drifts to the right before slowly correcting back.

Now I'm comparing the policy's learned weights against its observed behaviour: the horizontal position term in the first layer is tiny, so the lander barely corrects its drift, and the vertical term settles on hovering near zero speed instead of commanding a descent.

Still writing the network weights...

Still writing the network weights...

Writing out the remaining weight entries for the second layer, setting the output values for the units that matter and leaving the rest at zero.

