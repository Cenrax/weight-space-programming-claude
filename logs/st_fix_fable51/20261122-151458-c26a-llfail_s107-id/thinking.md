Still working through the heuristic code to see how it sets the angle target from the state.

Still checking the heuristic's angle target and hover target, and how the leg-contact override changes them.

Now I'm checking how the argmax over the four logits would reproduce the heuristic's priority, with hover winning over angle whenever its value is larger.

Now I'm working out how to soften the angle clip with tanh, and how the leg-contact override would set the angle and hover targets.

Still weighing whether to just zero out the angle and hover terms when a leg touches, and whether to boost the do-nothing logit so the lander settles instead of firing the main engine into the ground.

Now I'm weighing whether the leg-contact override needs a gated form, since a single tanh layer can't multiply the contact flag by the angle and hover terms. Another option is to skip the override and just boost the do-nothing logit when a leg touches, so the lander stops firing the main engine into the ground. Still, I want to keep the heuristic's small downward correction on contact in mind.

Now I'm considering a hidden unit that is active only when a leg touches and the lander is falling fast, since a single bias can't gate on both at once.

I'm checking how a leg-contact gate could use a hidden unit that depends on both leg contact and a downward speed threshold, since a single bias can't express that alone. I'm settling on offsets so the gate activates only when the vertical speed falls below about -0.1 with a leg touching, and stays off otherwise.

Working out whether a gated hidden unit is worth the extra complexity, versus just forcing action 0 on leg contact, since the heuristic's touchdown correction is small anyway.

Now I'm looking at whether the lander's body could still hit the ground on a hard landing, since the legs have limited rotation and could fold a little under impact.

Now I'm checking the leg's geometry: it sits about 18/30 below the lander's center and 20/30 to the side, tilted by roughly 0.9 radians, so its bottom reaches about 0.82 below center, well past the body's bottom at -0.33.

Checking whether the lander's body stays clear of the ground on a firm landing. The legs give roughly half a meter of clearance, so moderate impacts should be fine. The open question is whether firing the main engine during leg contact helps or hurts, since the heuristic does it to soften the fall.

Checking the lander's mass and engine thrust next, to see whether a short burst of main engine on touchdown would lift it off again.

Now I'm checking the lander's mass against the main engine's impulse, to see whether a short burst on touchdown would lift it off the ground again.

Now I'm estimating the main engine's net upward pull: thrust is about 1.75 times the lander's weight, so it would lift the lander at roughly 7.5 m/s² net. I'm also converting the velocity into observation units, which comes out to about a tenth of the physical speed.

Checking the numbers: gravity pulls the vertical speed down about 0.027 per step in observation units, and a firing main engine adds roughly 0.02 back, so the net effect is small. The trace I'm comparing against shows an average climb of about 0.017 per step, which is close enough to confirm the estimate.

Now I'm working out the side engine's effect: a small horizontal nudge per step, plus a torque from where the impulse lands relative to the lander's center.

Working out the side engine's torque: with action 1 the impulse pushes the lander right and rotates it counter-clockwise, and action 3 does the opposite.

Working out the side engine's torque, the angle target and the heuristic's angle rule: if the target is above the current angle, the angle correction is positive and the heuristic picks action 1, which is consistent with the earlier torque sign.

Now I'm noting that the physics sign convention checks out: a positive angle tilts the thrust leftward, so the heuristic's target of 0.5·x + vx correctly pulls the lander back toward the pad.

Now I'm looking at why the policy keeps hovering: it fires the main engine whenever the vertical speed drops below about -0.05, so it never settles into a descent.

Now I'm laying out the replacement network: the first layer gets 8 rows of 64 weights, the second 64 rows of 64, and the output 64 rows of 4, with every bias set as well.

Still working out how to zero out the unused hidden units, by setting their output weights to zero so they stop affecting the result.

Still weighing whether to zero the unused layer-2 columns one by one or rewrite the whole W2 matrix, since the full rewrite is far larger.

Now I'm deciding how to write out the replacement weights, choosing a row-by-row layout for the second layer so every entry is set explicitly, with unused units left at zero.

Now I'm writing out the heuristic's rules as a controller: the angle target is clipped from 0.5x plus vx, the hover target is 0.55 times |x|, and both are overridden to zero angle correction when a leg touches.

Now I'm checking whether the argmax over the four logits reproduces the heuristic's priority order, where hover only wins when it beats the absolute angle term and the threshold.

Working out how to express the absolute value of x, since the hover target needs |x| and a plain linear unit can't produce it.

Now I'm working out how to get |x| from tanh units, since the hover target needs it and a single linear unit can't produce it. Summing tanh(ax+b) and tanh(b−ax) and subtracting a constant gives an even function of x, which is the kind of shape I need, but I still have to check whether the curvature at zero is right for b > 0.

Checking whether a tanh-based pair can approximate |x|: with a negative bias, the sum of the two shifted tanh terms, minus a constant, gives a smooth even curve that starts at zero and rises with the magnitude of x. At x = 0.5 that evaluates to 0 − tanh(2) + 1.523, which comes out to about 0.56, so the shape looks usable.

Checking whether the hover target really needs |x|: the tanh-pair curve rises roughly linearly for larger offsets and stays small near the pad, so it works as a rough stand-in. Keeping the lander high while it's far off-center seems to give it time to correct sideways before descending.

I'm checking whether the hover target really needs |x|, and whether the lander can stay airborne and drift back toward the pad. The starting horizontal velocity can reach about 0.8 in observation units, which would carry it off-center if it descends too fast.

Now I'm weighing whether to include a hover target at all, since the descent could carry the lander off-center before it has time to correct sideways. Main-engine tilt gives roughly 0.027 per step of horizontal correction, which is much stronger than the side engines, so the tilt alone may be enough.

Working out how the vertical speed evolves under the hover rule: with the hover target at zero and the lander starting near y of 1.4, the controller stays in free fall until the vertical speed drops below about -1.5, and each step adds roughly 0.0267 to the descent rate.

Working out the vertical descent: with the vertical speed roughly tracking minus the height plus 0.1, the height decays at about 0.0225 per step, so dropping from 1.4 to around 0.1 takes roughly 44 steps of exponential decay.

Checking the lander's descent under the hover rule: the engine has to cancel gravity near the ground, so I'm working out whether it can slow the fall from about -0.4 to the target speed before touchdown.

Now I'm checking the timing of the descent: the lander has to slow from about -0.25 to the target speed before touchdown, and the engine has enough margin to do that. Initial drift is the remaining concern, since angle control reacts first and the main engine stays off during free fall.

I'm settling on the heuristic as it stands: the hover target keeps the lander high while it's off-center, which gives it time to correct sideways, and the heuristic has worked reasonably well in practice, so I'll keep it rather than redesign the descent.

Still weighing how to keep the pre-activations small enough that the tanh units stay close to linear, since the second layer's nonlinearity would otherwise distort the replacement weights.

Now I'm setting up the first hidden layer's tanh units to produce a soft-clipped angle target, from 0.5x plus the horizontal velocity, with the clipping limit around 0.4.

Now I'm setting the first hidden unit to a soft-clipped angle target, using tanh of 1.5x plus 3vx so the output saturates near 0.4.

Now I'm deciding on the scale of the first layer: keeping its features small so the tanh units stay close to linear, and letting the second layer pass them through nearly unchanged, with the scale compensated in the output weights.

Now I'm laying out the desired logits for the network, starting with a constant threshold and the angle term, which combines the soft-clipped angle target with the current angle and angular velocity.

Now I'm working out how to turn the heuristic's hover and angle targets into four logits, with the legs-contact case overriding the angle and hover terms.

Working out how to gate the second logit on leg contact: the |x| term could push it above the threshold while the lander sits on the pad, so I'd need to subtract it or add a constant offset there.

Now I'm thinking about how the legs-contact case should work: when a leg touches, I'd subtract everything from the second logit and add a gated unit that only turns on when the legs touch and the vertical speed drops below about -0.1.

Still working out the leg-contact branch, now sketching a gated unit that fires only when a leg touches and the vertical speed is falling fast.

Still working out how to gate the leg-contact branch: a single leg touching needs a different threshold than both legs, so I'm looking at how to saturate the leg count before it feeds the gate.

Still working out the leg-contact branch, now setting up a layer-1 unit that saturates the leg count and a tanh of the vertical speed, so the gate in the next layer can tell a hard landing from a resting lander.

Still sorting out how the two gated units should handle the legs, since a single combined gate would fire wrongly when both legs are down. Checking whether splitting it per leg, with each one gated on vertical speed, keeps the resting case quiet when neither leg touches.

Setting the leg-contact gate per leg: each leg's unit is tanh(40·leg − 42 − 40·vy), which stays off in flight unless the descent is very fast, and switches on once a leg touches and the vertical speed is below about -0.05. I'm adding both per-leg units into the second logit with a weight of 3.

Still working through the gated leg-contact units: each per-leg gate is kept at about -1 when no leg touches, so the second layer's hover output stays off in flight. I'm adding a scaled layer-2 unit that sums both gates with a bias, so the combined contact term goes to zero on the ground and fires only on a fast descent.

Checking whether the main engine should fire on contact: the heuristic's hover gate only triggers while vy is below about -0.1, so once the ground stops the lander the engine shuts off after a frame or two.

Checking whether the legs would fold under a hard landing: the joint torque limit resists folding only up to a point, so a strong enough impact could shorten the effective leg length and let the body touch down.

Now I'm working out how the leg joint's position on the lander changes when the leg folds, since the leg swings about the lander's center rather than staying in place.

Now I'm checking how the leg joint's constraint, with its local anchor offset, pins the leg's position to the lander's center as the leg angle changes.

Now I'm working out where the leg's position lands as the joint angle changes: at the rest angle the leg sits below and to the side of the lander's center, and as it swings out to about 0.4 rad the leg's center shifts sideways and up relative to that.

Working out where the leg's center lands once the joint is included: it sits at the lander's center minus the rotated anchor offset, so at rest it's below and beside the body, and as the leg angle changes the position swings around the lander's center.

Now I'm checking where the leg's center lands with the joint's local anchor: at the lower limit the leg sits beside the lander, and swinging the leg out shifts its center sideways and up, so I need to confirm the sign of the rotation before trusting that geometry.

Now I'm checking the leg's position relative to the lander's center, and the sign convention of the joint rotation, since my computed offset puts the leg above the body, which doesn't match how legs look when rendered.

Now I'm checking the leg's rest position: with the motor driving the joint toward its lower limit, the leg settles below and to the side of the lander, and I need to confirm the resulting bottom edge of the leg box.

Checking the leg's bottom edge at the higher joint angle: at about 0.9 rad the leg box ends up above the lander's lower edge, so if the legs fold that far the body itself might not touch the ground.

Working out how much impact energy the legs can absorb before the body touches down: the extra torque capacity on the two legs gives roughly 44 N of margin over the lander's weight, and the body only reaches the ground after the feet have risen about 0.23 m, so I'm checking whether that margin covers the energy of a typical landing.

Working out the touchdown margin: about 2 m/s, or roughly -0.27 in observation units, is where a landing could tip into a crash, so the heuristic's gentler touchdown speeds should be safe. Checking the rest position too, the lander's center sits near y ≈ 0 when resting on the pads.

Now I'm checking the final approach: the vertical target works out to a touchdown speed of about 0.75 m/s when the lander is centered, so the heuristic's gentle landing looks right.

Checking whether the horizontal drift stays small under that tilt-driven engine firing, which seems fine for now.

Now I'm checking the closed-loop stability of the angle controller: with the position and velocity gains, the characteristic equation comes out to s² + 0.04s + 0.0002 = 0, which looks like a well-damped response.

Working out the closed-loop response: the characteristic equation gives two real, overdamped roots, with a slow mode around a 170-step time constant. I'm checking whether the lander can settle within about 1000 steps from a starting offset of x=0.2 with vx=0.6.

Still weighing whether the heuristic's gains are fast enough: the slow mode means landing in a few hundred steps, and I'm deciding whether to leave them untouched rather than tune them without testing.

Still tuning the heuristic's leg-contact override on the angle side: the leg terms get pushed down hard while touching ground, and the hover gate for the second side-engine is being reworked so it only matters on fast descent.

Still shaping the leg-contact term in the heuristic's layer-two gating, where a tanh of the leg and vertical-speed terms decides whether the second side engine fires.

Working out how the contact term for layer two is scaled against the leg indicator, so that landed contact adds a net push.

Now I'm checking the leg-contact gate: with one leg touching, the threshold lands near a downward speed of about -0.05, and with both legs touching it lands near -0.04.

Settling on a threshold nearer -0.1 so that small bounces during settling don't fire the engine and delay the rest.

Now I'm checking the leg-contact gate's bias: with a leg touching, the threshold lands near a downward speed of about -0.1 for one leg and -0.09 for both, and I'm weighing whether to fire the main engine on touchdown at all, since a pulse of one or two frames might add a little upward lift.

Now I'm checking the x-drift case: the lander has to end up within about |x| ≤ 0.2 at rest, and since the heuristic only lets it descend once |x| is small, the landing should land near the centre.

Now I'm checking whether the lander can still touch down with |x| close to the 0.2 limit: the hover altitude drops to zero around |x| ≈ 0.18, so a touchdown near the edge of the allowed drift is possible.

Now I'm weighing a larger hover-target coefficient, around 0.8 times |x|, so the lander only touches down once it's well inside the allowed drift, and I'm looking at a quadratic shape for the altitude target near zero.

Still checking the hover-target shape: I'm trying a tanh-based form with a=3 and b=-1, which gives a small value near x=0.1 and about 0.06 at x=0.2.

Now I'm checking the hover-target shape: with the tanh form at a=3 and b=-1, the value stays small near x=0.1 and climbs to about 0.22 at x=0.2, 0.47 at x=0.3, and saturates near 1.5 for larger drift.

Now I'm testing a scaled version of the hover target, 0.8 times f(x), where the altitude works out to about 0.05 at |x|=0.1 and 0.18 at |x|=0.2, so the landing cutoff moves inward to roughly |x|≈0.145.

Now I'm checking whether the hover target's curve stays small enough near the pad, and I'm considering a steeper, quadratic-like shape so the lander only touches down once it's well inside the allowed drift.

Now I'm estimating when the engine fires on the way down: once the downward speed exceeds the gap between the lander's height and the hover target plus a small margin, so I'm checking how far it falls before that happens.

Now I'm checking the engine timing on the way down: it only fires once the downward speed outruns the gap between the lander's height and the hover target plus a small margin, which puts the first burn around step 39 at about 8 m/s and 6 m up. From there the engine has to shed roughly a thousand of speed-units, so I'm working out how far the lander drops before the velocity target catches up.

Checking whether the engine's downward pull can keep up with the tracking line: the engine's trajectory slope at this speed comes out shallower than the line's, so I'm testing whether it actually catches up.

Checking the engine's descent from the hover-tracking line: at this speed it can't keep up, so I'm simulating how far the lander falls below the line before the velocity catches up.

Checking the engine's descent against the tracking line: after the first burn, it keeps firing until the downward speed is near the target, then levels off at about y≈0.4 and follows the line down, so a landing with no x-drift would take around 140 steps. I'm still weighing how the initial downward speed changes that.

Checking when the engine kicks in on the way down: it fires once the downward speed outruns the gap to the hover target plus a small margin, which happens around a speed of about 1.17 with the lander near height 0.94. From there the burn is slowing the fall, and I'm estimating how far it drops before the velocity catches up.

Now I'm checking the engine's descent in the case of a positive initial speed: the burn keeps firing until the downward speed catches up with the tracking line near y≈0.25, so there's margin to spare. I'm also noting that the angle correction could take priority during the burn if there's horizontal drift.

Now I'm checking the engine's descent with a tilt of 0.4: the main thrust's vertical part is about 0.92 of full, so the net upward push drops to around 6.1 against gravity's 7.5, and I'm weighing how much that weakens the burn.

Now I'm sketching the first layer of the network, starting with a unit that computes the angle target from a blend of horizontal position and velocity.

Still weighing the tanh scaling for the angle target: a plain 0.4·tanh(3z) stays close to the heuristic's 0.1 to 0.4 range, though it undershoots a bit at larger z, so I'm comparing it against a 0.45·tanh(2.5z) alternative.

Now I'm defining the first-layer unit that mixes horizontal position and velocity into the tanh-shaped angle target, with a gain of 0.45. Next I'm setting up a second unit that tracks tilt and angular velocity through a tanh of a scaled combination, to keep the response close to linear over the expected range.

Now I'm finishing the angle term: it's the scaled target minus the tilt-and-rate signal, so A comes out as about 0.225T minus 2P. I'm leaving the damping as it is for now, then moving on to a vertical unit that mixes height and vertical speed through a tanh.

Now I'm defining the hover term as a pair of tanh bowls in |x|, scaled by 0.4, with a constant offset, then subtracting the vertical signal.

Checking whether the leg-contact gate could fire during flight: at a fast downward speed, the sigmoid on vertical speed starts to saturate near 1, which would wrongly trigger the landing branch.

Now I'm working out the leg-contact gate: a per-leg unit that should only switch on when a leg is touching and the lander is nearly stopped, so I'm checking the bias so it stays off during flight.

Still working out the leg-contact gate: the two-legged version was getting confusing, so I'm making it a single gate on the combined leg signal with the vertical speed folded in through a tanh of a tighter threshold.

Now I'm checking the leg-contact gate: a layer-2 unit that goes positive only when a leg is touching and the lander is slow enough, so flight terms can't wrongly trigger it.

Now I'm checking the hover-target design: a pair of tanh bowls in |x| that make the target smaller away from the pad, and whether the resulting offset still matches the heuristic. Next I'm weighing whether passing the layer-1 outputs through a tanh in layer two would shrink the angle target at saturation.

Now I'm weighing whether to pass each feature separately through layer 2 or to compute the final angle and hover combinations directly there, and I'm checking how the tanh scaling holds up when it's applied that way.

Now I'm checking whether the softened pre-activations still order the angle and hover terms correctly, since squashing both with tanh preserves their ranking even when the values get large.

Now I'm checking whether applying the same monotone function to each logit keeps the argmax unchanged, so the softened layer-2 units can stand in for the raw angle and hover terms.

Now I'm settling on the shared layer-2 units: the angle term is squashed with a tanh and reused as the positive and negated logit, and the hover term gets the same treatment, so the ordering between them stays intact.

Now I'm checking the leg-contact override: on touchdown, the engine and angle outputs get pushed down by a term that switches on when the legs touch, so the hover and angle logits are suppressed.

Now I'm settling the leg-contact gate as a layer-2 unit that scales the combined leg signal, with the vertical speed folded in through a scaled tanh, so it only fires when a leg is touching and the lander is nearly still.

Now I'm settling the layer-2 units: the angle and hover terms each get squashed with the same monotone function, so their ordering is preserved, and the leg-contact gate is built from a scaled leg signal and a separate vertical-speed unit.

Now I'm checking the angle-action signs at θ=0: the left-orientation engine's impulse points to the right of the lander, so the side-engine x-contribution comes out positive for that action.

Working out the side-engine direction for action 1: the impulse pushes the lander left, applied above and to the right of center, which gives a counterclockwise torque and so increases the angle.

Checking the main engine's thrust direction for θ>0 next.

Checking the trace against the main engine's thrust: at angles above zero the impulse pushes toward negative x, which matches the heuristic's angle target pulling the lander left when it sits right of the pad. Next I'm comparing the observed velocity drop over t=40 to 110 while the angle stayed positive.

Now I'm checking the sign conventions in the Q and P terms: the hover part minus 2Q, with Q built from height and vertical speed, and the angle part 0.5 times the angle target minus 2P.

Now I'm settling the angle term as a tanh of 0.225 times the angle target signal minus twice the tilt-and-rate signal, so it stays close to linear over the expected range.

Now I'm checking the output layer's constant term, L0 = tanh(0.05), which sits alongside the softened angle and hover units.

Now I'm checking the contact override terms, with the leg gate pushing the angle and engine logits down and the constant offset holding the hover logit up.

Now I'm checking the leg-contact override: when a leg touches, the hover logit gets pulled down by the gate, and at zero horizontal offset the hover term comes out near zero, so the landing branch only wins once the vertical speed is small enough.

Now I'm checking the threshold for the leg-contact gate: with the hover term near 0.14 at vy=-0.1, the gate needs G2 above about 0.41, which means vy has to be below roughly -0.11 before the landing branch fires.

Now I'm checking the leg-contact override: with both legs down and the engines off, the lander settles and Box2D puts it to sleep after about half a second of near-zero motion.

Now I'm checking the gated G2 unit: with both legs touching, the gate term comes out near 80 minus 84, which leaves about -4, so the unit stays well-behaved.

Now I'm checking the tanh-shaped bowls for the |x| hover term, with B1 and B2 pushing the hover value down as the lander moves away from the pad.

Now I'm checking the hover target's scale: setting it to 0.8 times f(x) gives about 0.046 at x=0.1, 0.10 at x=0.15, 0.18 at x=0.2, and 0.37 at x=0.3.

Now I'm checking the hover target's scale at larger offsets: at x=0.5 it comes out around 0.8, so the lander would settle near y≈0.7 and stay there until the horizontal offset shrinks.

Now I'm estimating the x-dynamics under the heuristic: with the angle target at about 0.25 when x is 0.5, the horizontal push builds slowly, so the return should take a few hundred steps and still fit well within the time limit.

Checking whether a faster gain on the angle target, something like 1.0x + 1.5vx, would shorten the return, and the damping roots work out to a much quicker slow mode.

Weighing whether to raise the position gain or keep the heuristic's values, since a stronger pull would shorten the return but risk overshoot.

Checking the time-constant estimate: with the gains at kx=1 and kv=1 the loop is critically damped, with a time constant near 50 steps, so the return from x=0.5 should take roughly 200 steps. I'm still doubting that simple accel model, though.

Now I'm weighing a position gain of 0.7 against the heuristic's 0.5, since a stronger pull on x should shorten the return while keeping the damping close to critical.

Weighing a position gain of 0.6 against the heuristic's 0.5 with the damping kept at 1.0, since a slightly stronger pull should shorten the return without losing much stability.

Now I'm weighing whether a position gain of 0.6 is enough of a change from the heuristic's 0.5, and then moving on to how the vertical tracking targets velocity and what touchdown speed that produces.

Now I'm estimating the time budget for the worst case, starting with the lander drifting right at 0.8 and sinking fast, so the horizontal and vertical motion both need to settle before the step limit.

Now I'm checking the angle rate: the observed angular velocity converts to a rotation rate of about 0.05 per step, so a value of 0.16 would only move the angle roughly 0.008 per step, which makes reaching the 0.44 target look like it would take around 55 steps.

Checking whether the angle gain could be raised: with the target set by angle_todo = 1.0(targ−θ) − ω, the angle would converge in about 20 steps instead of 40, though the side-engine torque is orientation-dependent, so I'm keeping the heuristic's gain for now.

Working through the x-loop time constant again, now with the duty cycle during hover and the horizontal thrust per main-engine step folded in.

Now I'm checking the x-loop's characteristic roots at a position gain of 0.6, which gives a slow mode near -0.007 and a time constant of roughly 135 steps. Raising the gain to 1.0 would make it critically damped with a shorter time constant, but it would take longer to settle in practice.

Settling on a position gain of 0.8 with damping at 1.0, since that gives a damping ratio near 1.1 and a slow mode that should bring the lander back within a few hundred steps. I also want to confirm the horizontal thrust per main-engine step: the impulse works out to about 0.35 m/s per step, and the observed x-velocity scales that by 0.2, giving the 0.07·sinθ term I had assumed.

Now I'm checking the leftover drift estimate: during the recovery, about 40 steps with the engine on and the angle easing toward 0.4, vx falls back to roughly zero while x has grown to around 0.36, so the return still has to cover that distance.

Checking the hover target at x=0.36: it comes out near 0.5, which is above the lander at y≈0.25, so it will climb to around 0.4 before the x-correction finishes.

Now I'm weighing how the hover target's scale sets the landing threshold, and I'm settling on 0.7 instead of 0.8 so the lander only descends once the horizontal offset is small enough.

Checking the hover target's constant: 0.35 times 1.523 comes to about 0.533, so the bias term is set.

Now I'm checking the landing itself: with the lander around |x|≈0.15 and a small leftover sideways speed, it should slide only a little on touchdown, and the angle should be close to level by then.

Now I'm setting the first hidden layer's weights so one unit tracks the horizontal offset plus velocity, with its gain scaled to 2.0 on position and 2.5 on velocity.

Setting the remaining weights for the output units next.

Still setting up the weights for the second layer, with the lander's angle unit and the hover unit each taking inputs from the first layer.

Still filling in the weight matrices, now the third layer's output rows for the angle unit, hover unit, and gate.

Checking the output layer's sign convention: the angle unit should be tanh of the angle target minus the current angle and rate, so I'm confirming that the layer-two weights and bias give the right value before moving on.

Now I'm checking the sign convention on the angle unit and the threshold, then running the initial state through the first layer.

Now I'm checking the first hidden-unit outputs on the initial state: the angle-target unit comes out around 0.32, and the hover-related units are negative and still need the bias term.

Checking the landed case now: with the legs in contact and the lander level and still, the leg unit saturates and the gate flips to the ground-contact branch, where the angle unit's output comes out near zero.

Now I'm checking the touchdown case: with the legs partly in contact and the vertical speed around -0.15, the ground-contact unit comes out near one and the descent-speed term is strongly negative.

Now I'm checking the touchdown case again: with the legs in contact and the vertical speed small, the ground-contact unit comes out near one, so the main engine fires to soften the landing.

Writing out the weight matrices for the network now, with the unused rows of the first layer left at zero.

Still filling in the weight matrices, keeping only the first layer's used rows and the output rows that matter, since the unused units will output zero anyway.

Writing out the first-layer weight rows now, filling in the input-to-unit connections for x, y, vx, vy, θ, ω and both leg contacts.

Still writing out the first-layer rows and the second-layer weights.

Still writing out the weight rows and checking the sign conventions for the output units.

Checking how the hover target and the gravity-compensation term combine near the ground, with the vertical speed and height folded into one bias.

Checking the angle control's stability now: the target comes from the soft-clipped angle plus the angle and rate terms, and the side engine fires in a deadband around zero, so the rate should only chatter slightly.

Checking the touchdown case with the legs partly down, and whether the lander might flicker between contact and free-air near the hover height.

Now I'm weighing whether the hover target should be scaled up a bit more, so the lander only touches down when it's nearly over the pad.

Now I'm setting the hover coefficient to 0.9 and rescaling its weights to 0.45, so the lander only touches down once it's nearly over the pad.

Now I'm checking the hover target's slope at larger offsets: at x=0.5 it reaches about 0.9, which would make the lander climb to around 0.8 before it comes back toward the pad, costing extra time.

Now I'm weighing whether the hover target needs to climb at all when the lander is far off-pad. Raising it only costs time and fuel, though a higher hover gives some margin while the lander tilts to recover.

Still working out the hover target's shape. Trying a flatter form, with the slope reduced by tanh(2x−1) and tanh(2x+1), to see whether the target stays low near the pad.

Now I'm checking the hover target's shape with the coefficient at 1.0: the tanh form gives about 0.025 at x=0.1, 0.1 at x=0.2, 0.22 at x=0.3, and 0.56 at x=0.5, so it stays low near the pad and only rises toward the edges.

Now I'm weighing whether a hover coefficient of 0.9 with the tanh form keeps the lander low enough near the pad without making it climb too far at larger offsets; the lander might oscillate vertically at low hover altitudes, so I'm checking the amplitude of that bang-bang motion.

Checking whether a hover coefficient of 0.9 keeps touchdowns inside the pad: at |x| around 0.15 the hover height drops low enough that the legs graze the ground, which would cut the engine and land it there, still within the pad. At |x| of 0.2 the clearance is comfortable, so it won't touch down early.

Now I'm deciding how tight the landing zone should be: a slightly higher hover coefficient would keep touchdowns closer to the pad center, at the cost of some extra time, and there's plenty of time budget left.

Now I'm checking the edge cases: whether the gating on the leg-contact unit keeps the main engine off once the lander has touched down, and whether the tilt could tip it over after landing.

Checking the leg-contact gating: with both legs down the term saturates near -4, so the main engine stays off once the lander is on the ground.

Now I'm checking the angle-control gain against the priority comparison: the heuristic picks hover only when its value beats the absolute angle term, and the tanh logits should preserve that ordering.

Checking whether the engine still recovers in time from the worst-case start, with full initial velocities, since the side engine may delay the angle correction by a few frames.

Checking how the angle loop settles: it drives the angular velocity toward half the gap between the target and the current tilt, with a small chatter of about ±0.05 on the error. During recovery the error stays around 0.05 to 0.1, so the correction should still finish in time.

Checking the recovery from the worst-case start: the hover target sits higher around x≈0.3, so the line the lander has to track is steeper, and the main engine should stay on from about step 24 until it rejoins that line.

Now I'm estimating the descent with full engine thrust, stepping forward from the engagement point: by about step 60 the vertical speed has eased back near zero and the lander has climbed back to the ground.

Checking the terrain near the pad: the helipad is flat from about x=6 to x=14 meters, which maps to observations of roughly −0.4 to 0.4, so a landing at x≈0.4 would still sit right at the pad's edge.

Now I'm checking the terrain profile: the smoothing averages each chunk with its neighbors, so the helipad stays flat at about 3.3 across the middle chunks, while the chunks at its edges vary with the random height.

Checking the terrain beyond the helipad: just outside the flat pad the smoothed heights climb, reaching roughly 0.4 in observation units at |x| above 0.4 to 0.6, so a lander that dips low during recovery could clip higher ground there.

Now I'm checking the worst case, where the lander drops to about y=0.08 near x=0.4, and the terrain just past the pad edge at x≈0.5 could reach roughly 0.15, so a collision there is possible.

Now I'm checking a more conservative descent: weighting the vertical speed more heavily in the hover target so the lander slows down sooner and dips less before the engine takes over.

Now I'm working out how a slower descent line, with the vertical speed weighted more heavily, would still catch the lander before it dips too close to the ground.

Now I'm reworking the descent target to weight vertical speed more heavily, so the lander slows earlier and avoids the deep dip near the terrain. That should make the landing softer, though it stretches the descent out a bit.

Now I'm checking the vertical loop: with the line set to vy = -0.5(y - h) - 0.05, touchdown speed should come out very soft, around -0.03 to -0.05, so the contact engine rarely needs to fire. The one thing I'm still watching is whether hovering near the ground while |x| oscillates stays stable, but the tracking should be first-order and damped.

Now I'm checking the terrain at x=0.5 to see whether a hover target of around 1.0 there would send the lander into higher ground.

Now I'm checking the descent line: the lander drifts a bit, then the altitude target drops as the horizontal offset shrinks, so it follows along. The hover coefficient also means the vertical speed is weighted more heavily, with the line set to vy = -0.5(y - h) - 0.05.

Checking whether the x-loop's fast mode, with a time constant of roughly 30 steps, is comparable to the angle loop's lag of about 40 steps, since that could cut into damping.

Now I'm checking the velocity loop: with the angle lagging the target by about 40 steps, it comes out underdamped, oscillating with a period near 200 steps.

Now I'm looking at the angle loop's gain: with the gain raised to 1.0, the response time drops to roughly 20 steps, and the velocity loop comes out better damped.

Now I'm checking the angle loop: raising its gain to 1.5 would speed the response to about 13 steps and improve damping, though the inner bang-bang side engine would need to keep up with the faster target.

Now I'm checking the stability of the third-order system: I'm testing whether the characteristic polynomial's root near s ≈ -0.0055 holds up with the current gains.

Checking the characteristic polynomial's remaining quadratic: the slow root sits near -0.0055, and the leftover pair has a damping ratio of about 0.32.

Now I'm checking the characteristic polynomial with the stronger angle gain: the root near s ≈ -0.01 is the slow mode, and the leftover quadratic is the one I still need to factor.

Now I'm checking a stronger velocity gain of 1.5 with the angle gain at 0.8 and the angle lag at 0.05, where the slow root comes out near −0.006.

Checking a higher angle gain of 1.5 next, to see whether the characteristic polynomial's slow root and damping improve.

Now I'm weighing a steeper angle gain of 1.5 against a more moderate 1.0, since the faster rotation it allows is the main thing I'm unsure about.

Checking the angle loop model: with the inner bang-bang keeping the angular acceleration near zero, the angular velocity settles at g(target − θ), so the angle approaches its target with a gain of 0.05g per step. That gives a = 0.025 for g = 0.5, and a = 0.05 for g = 1.0.

Converting units, the observed angular velocity is 0.4 times the radian value, so each step the angle changes by 0.05 times the observed value.

Working out the body's inertia as a rectangle, with the legs adding a little more, so the total comes to roughly 0.95 and the per-step angular change lands near 0.047 in observed units. That's close to my earlier estimate, so I'll go with a gain of 1.0 for the angle loop.

Now I'm settling the angle loop's control law: the target is 0.45T minus the current angle and angular velocity, and I'm smoothing the sign-like term by passing a scaled sum of angle and velocity through tanh so the response stays monotone.

Now I'm checking the deadband: with a threshold of ±0.05 on the angle error, the angular velocity can jitter by that much, which only makes the tilt jitter slightly, so it's acceptable. I'm also looking at a slightly weaker x-gain of 0.6 with the same damping: the slow root moves to about -0.007, and the leftover quadratic still needs checking.

Now I'm checking the third-order characteristic polynomial with the angle gain at 1.0 and the velocity gain at 1.2, where the slow root sits near -0.0077 and the leftover quadratic gives a damping ratio I still need to pin down.

Now I'm settling the vertical gains, and the horizontal tilt law is tanh(2x + 2.5vx), clipped at ±0.45 rad.

Now I'm weighing hover against the angle correction: the angle error is larger now that the gain is doubled, so the engine waits until that error drops below the hover term.

Now I'm checking the touchdown behavior: with the vertical tracking at vy = -0.5(y - h) - 0.05, the lander should settle just above the ground, then come down gently at about -0.15 m/s when contact happens.

Now I'm checking whether the lander can settle gently at touchdown, since vy stays near -0.02 ± 0.03 and the engine might refire as the legs leave the ground.

Now I'm checking whether the lander can sit gently on its legs without the engine refiring. When contact holds, the engine stays off and the lander rests; the risk is a brief hop if the legs lift for a frame while it's still sinking, so I'm looking at whether that flicker can repeat.

Now I'm checking whether the landing leg can bounce the lander back up. The engine would need several consecutive firing frames to lift off, and once contact holds it stays off, so a bounce seems unlikely.

Checking the hover threshold against the descent line: hover equilibrium sits at y = h − 0.1, and the descent line gives zero vertical velocity at that same height, so the two agree. I'm also confirming that a touchdown at |x| < 0.13 needs the hover height below 0.1, and it works out at about 0.096.

Checking the hover and touchdown edge cases: the landing is only accepted inside |x| < 0.13, and the x-loop would need roughly 100 steps to bring an offset near 0.15 in, so I'm checking whether the lander stays stuck hovering low during that time.

Now I'm setting the layer-1 features: horizontal tilt from x and vx, a tilt-and-rate term for the angle, and a height term from y and vy, each squashed with tanh. I'm also adding two side-boundary terms at x = ±1 so the lander's horizontal position is tracked separately.

Still writing out the layer-2 and layer-3 formulas for the angle, hover, and leg-contact outputs.

Now I'm checking the hover condition near the start, where the lander is high with no horizontal offset, and whether the vertical velocity term keeps it from firing too early.

Checking the descent timing: the vertical loop engages around vy ≈ -0.74 and then tracks a line down toward the ground, which should take roughly 200-215 steps. Time isn't a constraint here, so a softer descent would be the safer choice.

Checking how the hover and touchdown cases interact: the lander should settle gently on its legs, and if x drifts, the slow horizontal loop can bring it back toward center within a few hundred steps.

Now I'm checking the hover priority near the ground: with a persistent angle correction of about 0.1, the hover term has to climb above that to win, which pushes the altitude down a little.

Now I'm weighing whether the hover coefficient needs raising: persistent angle corrections could pull the hover altitude down toward the ground at |x| near 0.2, so I'm considering a coefficient of 1.5 to keep h(0.2) comfortably above zero.

Now I'm raising the hover coefficient to 1.4 so the hover altitude stays well above the ground even when the angle correction pulls it lower, with the landing threshold still comfortably clear.

Now I'm checking whether the hover term can push the lander too high: at x around 0.7 the target climbs past the top of the view, which wastes time, though it doesn't end the episode. Tilt and the reduced vertical thrust mean the climb takes about 90 steps.

Now I'm thinking about whether the bowl is too steep at large x: with the current shape the hover target keeps climbing past the start height, so I'm checking a flatter version with a smaller offset.

Now I'm testing a flatter bowl shape for the hover target, with a smaller offset so it stops climbing so high at large x, and checking whether the altitude at |x| near 0.1 to 0.2 still stays safely above the ground.

Now I'm testing a slightly higher coefficient, 1.2, to keep the hover altitude near |x| = 0.15 to 0.2 comfortably above the ground.

Now I'm settling the hover shape: I'm switching to a flatter bowl with a smaller offset and a coefficient of 1.2, so the hover altitude stays well above the ground near |x| = 0.15 to 0.2 and doesn't climb past the starting height at large x.

Working out the hover bias: I'm setting the hover coefficient to 1.2 and the offset to 0.7, with a bias of 0.725 on the output. Checking the edges, the altitude stays near 0.08 at the centre and about 0.1 at |x| = 0.12, and it won't climb above the starting height even at large x.

Now I'm checking the initial transient for the maximum starting horizontal velocity, where the angle target is around 0.45 under the new gains.

Now I'm checking the initial transient at maximum starting horizontal velocity: the angle target sits near 0.45, so the side thrusters fire until the rate settles, and the main engine should take over around step 8 to 10 while the tilt is still small.

Checking the layer-2 gating on contact: the leg-contact term is heavily negative, so the angle and hover outputs can only win when the hover signal is strong enough to overcome it.

Checking the contact threshold: with the hover output near 0.17 at x≈0.13 and vy≈-0.1, the gated hover signal only overrides the leg-contact term once vy drops below about -0.11. The angle output on contact is pushed far negative, so it can't fire.

Still setting the weights for the hidden layer, checking that the unused units output zero.

Still filling in the weight matrices: the first layer rows for x, y, vx, vy, θ and ω, with the unused units kept at zero.

Still filling in the weight matrices for the hidden layer, with the unused units kept at zero so they contribute nothing.

Checking the angle loop's gain: with g=1, the side engine's pulse of about 0.05 per step means a 0.45 target takes around nine steps of firing, during which the main engine stays off if the angle error is larger than the hover signal. Then the descent should recover within about a dozen steps.

Still checking the touchdown case: if the lander tilts, one leg should hit first and the override lets it settle onto the other.

Checking the main engine's behavior on contact: it fires along the body axis through the centre, so it produces no torque, just a small lift. I'm weighing whether that lift is harmful when the lander is tilted and coming down on one leg.

Checking the worst case for timing now: starting at x≈0 with vx up to 0.8 and vy up to 0.53, the horizontal excursion should be around 0.35, with convergence back toward the pad in roughly 300 steps, well within the 1000-step limit.

Checking the overshoot on the x-loop: with ζ=0.5 the sideways swing could carry past the pad to about -0.06, which should be fine. The remaining question is whether the hover-side term is well-behaved enough to leave the ground as the lander settles.

Now I'm checking the diagnosis text, where the main-engine bias is the largest term and the vertical-velocity units are what keep the policy hovering rather than landing.

Now I'm looking at the diagnosis: the main-engine output is the strongest bias term, and the vertical-velocity units push it on whenever descent speed exceeds a small threshold, so the policy holds its speed near zero and never lands.

Now I'm getting into the diagnosis: the vertical channel seems to hold velocity near zero rather than descend, with the main engine strongly biased on, and it has almost no sensitivity to altitude. The trace backs that up, since after about step 40 vertical speed never drops below -0.09 and height only falls slowly, and the horizontal drift to 0.64 takes around 800 steps to recover.

Still filling in the weight matrices, counting out the 64 values per row and settling how to write the zeros.

Still laying out the first weight row with its zeros counted in groups of ten.

Still filling in the weight rows for the first layer, with the input-to-unit coefficients for vx, vy, θ, ω and the leg contact.

Still filling in the weight rows, this time the second layer's entries and the output biases.

Still filling in the weight rows, now the output biases and the hover check.

Now I'm checking a descending case right over the pad, starting at x=0.05 and y=0.3 with no horizontal or vertical velocity.

Now I'm checking a descent right over the pad, with the lander at x≈0.05 and y≈0.3 falling at about -0.25. The main engine should fire here, since the network's output comes to about 0.11, above the 0.05 threshold.

Now I'm writing up the diagnosis: the vertical channel acts as a velocity hold near zero rather than tracking altitude, with the main engine biased on.

Now I'm writing out the weight matrices row by row, keeping the zeros in place for the units that aren't used.

