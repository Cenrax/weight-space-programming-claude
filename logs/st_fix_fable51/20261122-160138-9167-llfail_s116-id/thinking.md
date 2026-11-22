I'm working out why the lander hovers rather than landing: the trace shows it descending very slowly, with the main engine firing on about 580 of 1000 steps, so the policy is overcorrecting against gravity whenever vertical speed dips slightly negative.

It drifts to x≈0.48 before coming back, and the plan is to hand-build a controller inside the MLP: tanh hidden units in a near-linear regime, with the output logits as linear functions of the state. I'm also weighing a classic hover-and-angle heuristic from gymnasium's lunar lander, with its targets, clamps and PD-style corrections.

I'm sketching how the hand-built controller would pick actions: the main engine fires when the hover term beats both the angle term and a small threshold, and otherwise the side engines are chosen by the sign of the angle term. I'm trying to map that onto the output logits, so the main-engine logit tracks the hover term and the two side-engine logits mirror the angle term, with a threshold logit near 0.05.

Checking that the argmax over those four logits reproduces the heuristic's branches, including the 0.05 threshold and the sign of the angle term. The |x| part of the hover target is the one piece a purely linear readout can't express, so I'll need a hidden unit to supply it.

I'm weighing whether the |x| term in the hover target can be built from tanh units: a pair of tanh units on a shifted copy of x gives a step rather than a ramp, so it doesn't directly reproduce the absolute value. Since that term only keeps altitude up when the lander is far from the pad, I'm considering simply dropping it.

I'm wondering whether the |x| term in the hover target is worth keeping, since tanh units can't produce a clean absolute value from a shifted input. Without it the lateral correction might be too weak once the lander drifts far from the pad, so I'm weighing whether a different approximation could work.

I'm now considering a staircase of shifted tanh units as a way to approximate the absolute value, summing steps at several thresholds to build up a ramp.

I'm checking whether the |x| term in the hover target can be kept by summing several shifted tanh steps, which would approximate a ramp, since the heuristic's descent target depends on it.

I'm checking the sign and size of the descent target near the ground: the vertical speed the hover term asks for scales with height, so the lander free-falls from the top and only starts throttling once it's close to the pad.

I'm checking whether the main engine can decelerate the lander fast enough near the ground, since its per-step impulse is roughly 13 times the throttle factor of about 0.133.

I'm estimating the lander's mass from its polygon area, which comes out to about 0.96 square meters, so a density of 5 gives a body mass of roughly 4.8. I'm also starting to account for the legs, which add a little more mass.

I'm now estimating the main engine's impulse per step at about 1.73, and dividing by the roughly 4.96 kg mass gives a speed change of around 0.35 m/s each step, which is a sizable deceleration if it's sustained over the 50 steps per second.

Working through the units now: the per-step engine impulse works out to about +0.047 in the normalized vertical speed, against gravity's roughly -0.027, so firing the main engine nets about +0.02 per step. I'm also converting the normalized height's change per step from the vertical speed, which comes to a factor of about 7.

I'm checking the descent law against the trace: vertical speed near -0.07 gives a height drop of about 0.0016 per step, which matches the 0.0225 scaling. Setting the hover term to zero, the heuristic lets the lander track a vertical speed of roughly -(y + 0.1), so height should decay exponentially toward the pad.

I'm checking the descent law in the heuristic: once the legs touch, it zeroes the angle term and only fires the main engine when the vertical speed is below about -0.1, so the lander mostly settles rather than hovering.

I'm checking where the lander's body center sits relative to the pad when it's at rest, since the height reading is zero at that point and the legs' joint anchors determine that offset.

I'm checking where the lander's body center sits relative to the pad at rest, since the joint anchors on the legs decide the height reading when it's resting. The anchor offsets look odd, so I'm going to assume the leg override covers the settled state.

I'm settling on a simpler rule for when the legs touch: instead of gating the hover term, I'd just push the do-nothing logit up, letting the lander settle under gravity even if one leg is still airborne.

I'm considering a leg-contact term that only partly suppresses the main engine, so a strongly negative vertical speed could still override it, though that would almost never happen in practice.

Now I'm going over how the terrain outside the pad varies in height, which could catch the lander if it drifts sideways, and how the pad's chunks are set to the helipad height.

I'm checking the pad's flat stretch against the lander's starting position: the pad sits around x = 8 to 12, so success requires staying within about 0.2 of center. I'm also working out how large the random initial push is, since one step of up to 1000 N would give the lander a sideways kick of about 4 m/s.

Now I'm working out the lateral velocity: vx is about 0.6 in observation units, roughly 3 m/s. The side engine's impulse per step is small enough that it only nudges the lander a little each frame.

I'm clipping the target tilt with tanh so it can't exceed about 0.4 rad, since an unclipped angle near 0.85 rad would cut the main engine's vertical thrust too far.

I'm checking the sign convention for the angle control: a positive angle_todo should fire the left orientation engine (action 1), so I'm working through the direction of the side engine's impulse to confirm it.

I'm confirming the sign convention: firing the left orientation engine (action 1) pushes the lander slightly left but applies a counterclockwise torque, so the angle increases.

I'm checking the sign convention once more: positive angle fires the main engine's thrust toward the left, so tilting the lander back toward center when x is positive matches the heuristic's angle target.

I'm sketching the logits as linear combinations of the heuristic's terms: a constant plus a leg-contact term for do-nothing, the angle correction with its sign flipped for the right side engine, and the hover correction for the main engine. I'm planning to scale them all by the same factor, since that leaves the argmax unchanged but keeps the tanh hidden units in their near-linear range.

I'm now weighing how to lay out the 64 hidden units: only a few are needed, so the rest could be zeroed out, though replacing every row of the weight matrices would be tedious but workable. I'm also keeping the inputs small enough that tanh stays in its near-linear range, with saturation reserved for the clipping I want.

I'm weighing whether to zero out the unused hidden units or set them up to pass through, since either way every weight row has to be written explicitly, which means a lot of numbers in the second layer.

I'm weighing whether to zero out the unused hidden units in both layers, since that means rewriting most of the weight matrices element by element, and I'm leaning toward just zeroing their outgoing weights in the final layer instead.

Working through the weight layout now: the unused first-layer units can be zeroed out, since tanh(0) = 0 means their outgoing weights don't matter. That leaves only the used first-layer rows of the second-layer matrix to fill in, along with the bias vectors.

Setting up the weights now: the unused first-layer units get zero weights and biases so they output exactly zero, and the same goes for the second layer, so only the handful of units I actually need carry signal into the logits.

I'm scaling the first hidden unit so it saturates at about ±0.4, which gives the angle target its clip, with the gain set so small inputs pass through nearly linearly.

I'm checking the terrain outside the pad, where the ground can sit higher than the helipad, which is why the hover target tracks |x| rather than dropping to zero.

I'm checking what happens when the lander is low and off to one side: the terrain there rises above the pad, and with the main engine idle during free fall there's no lateral thrust to pull it back, so the drift could carry it into a crash.

Now I'm estimating how far the lander drifts during free fall: it starts at height 1.4 with a downward speed of about 0.5, and the main engine stays off until the descent is fast enough to need braking.

I'm estimating when the lander has to start braking: free fall for about 22 steps brings it to roughly height 1.0 with a downward speed near 8 m/s, and then the main engine's net deceleration is small enough that it would take around 45 steps to slow down to a gentler descent.

I'm estimating how far the lander drifts sideways during free fall: with vx around 0.8 in observation units, it covers a fair distance over the roughly 22 steps before the main engine starts braking, and the engine can't correct lateral motion while it's off.

Now I'm checking the lateral side: at the heuristic's angle target of 0.4, the main engine's sideways push comes to about 6.8 m/s² while it fires, so lateral speed can be cut down quickly once the engine is on.

I'm weighing how reliable the heuristic is as a reference, since I half-remember it working but haven't verified its success rate.

I'm weighing whether the heuristic's success rate is good enough to rely on, and whether I can improve the touchdown by slowing the descent near the ground. On contact, I'm thinking about either giving the legs a strong do-nothing bias or having them apply a small braking term instead, since a leg touching down at around 1.1 m/s could still bounce the body.

I'm weighing a different gain for the descent: a stronger pull on vertical speed, so the lander touches down more gently without relying on the leg-contact override.

I'm settling on a leaner gain for the descent, with vertical speed weighted more heavily, so the lander lands gently. I'm still weighing whether the leg gating is needed at touchdown, since the leg-contact override may not be necessary if the stronger vertical term already keeps the touchdown slow.

I'm checking the leg-contact case: when the legs are on the ground with vertical speed near zero, the side engines shouldn't fire, since a small tilt could keep the lander from settling. So the legs should trigger an override that makes the lander do nothing.

I'm settling on the leg-contact case: once a leg touches the ground, the lander should do nothing, so I'm considering giving the main engine a large constant bias from the leg sensors so it never fires on touchdown.

I'm checking a leg-dependent gate: with both legs down, the main-engine threshold rises to about 0.35, so it never fires at touchdown, while with one leg down the threshold drops to 0.2. I'm also wondering whether the side engines would stay quiet unless the angle error or angular velocity gets large, in which case a single leg on the ground could still tip the lander.

I'm settling on the leg-contact gate: each leg adds 0.3 to the main-engine threshold, so with both legs down it rises to about 0.65 and the engine effectively never fires on touchdown. I'm still working out how to express |x| with tanh units, since there's no direct absolute-value term available.

I'm trying to build |x| out of tanh units, since there's no direct absolute-value term. One option is to approximate relu(x) with a sum of shifted tanh steps, or to pair a sign-like unit with a linear one, but a simple sum of the two won't give me the product I need.

I'm working out how to approximate |x| with tanh units, using a staircase of shifted tanh steps to build a relu-like ramp.

I'm settling on approximating |x| as a staircase of shifted tanh steps, with the step centers spaced so their sum forms a nearly linear ramp.

Still working out the |x| approximation: I'm summing shifted tanh steps on each side, and at x = 0 the staircase gives only about 0.02.

I'm checking the |x| approximation at x≈0.45 and 0.7, where the staircase sum lands near 0.40 and then saturates around 0.6. That's close enough that I'm leaning toward using the six-unit version rather than reworking it with fewer steps.

I'm now setting up the first-layer units for the linear terms. One unit will give a clipped target angle from x and vx, and I'm starting on a second unit for the angle error, built from θ and ω.

I'm settling on a side-engine unit that is roughly linear in the angle error, with the tanh gain kept at 1 so the inputs stay mostly in range. The target angle then comes out to about 0.2 times the first unit plus this new unit.

I'm scaling the hover unit down by half, with its tanh argument halved, so it compresses less at large altitude and velocity errors, and then doubling it back in the later combination.

I'm settling on a scale factor for the hidden units: computing everything on half-size logits keeps the tanh arguments under about 0.6, and since the argmax is unchanged the thresholds just halve to match. I'm now looking at whether the second layer can stay roughly linear too, or whether I'll need another way to handle that.

Still setting up the first-layer units, now with the scaled-down linear terms for the hover and angle controls.

I'm encoding the absolute value |x| with six shifted tanh steps, three per side, and I'm still sorting out the scaling and arguments for the first-layer units that handle the height and tilt terms.

I'm setting up the second layer now, defining the first-layer leg-contact unit as a saturating bump and planning to scale the angle term by the relevant weights.

I'm converting the hover and angle targets into scaled first-layer terms, and now I'm folding them into the second layer with the hover gain halved to keep the tanh arguments small.

I'm wiring the third layer now: the main-engine logit gets a bias plus a leg-contact term that pushes it down at touchdown, while the side-engine and hover logits pass through from the second layer.

I'm now checking the sign of the angular-velocity term and how the angle target feeds into the angle correction, since the heuristic has to stay consistent with the dynamics.

I'm checking the angle and hover corrections once more: a positive angle error drives the side engine to raise θ, and a falling lander with the target below it fires the main engine. I'm also wondering whether a large tilt could make the side engine win the argmax and keep the lander falling, though the angle corrections should be quick enough to prevent that.

I'm estimating the side-engine turn rate from the thruster impulse, lever arm, and an approximate inertia, which gives a per-step change in the angle observation of about 0.05.

I'm checking the angle controller's gain: the error term is halved, and the switching line puts the allowed angular rate at about 1.25 times the error. That makes the approach to the target slow and overdamped, with the error decaying roughly exponentially.

Still weighing whether the heuristic's gains could be tightened, but testing isn't possible here, so I'm leaning toward leaving them as they are.

I'm checking whether the lateral drift matters: with the target angle saturated at full tilt, the main engine stays off until the vertical error grows enough, so vx keeps carrying the lander sideways for roughly twenty steps.

I'm checking how a possible upward initial velocity would affect the timing: the lander would rise first, then fall for a long stretch while drifting sideways, before the hover logic starts firing.

I'm estimating how far the lander drifts after a long free fall from the upward start, roughly 0.6 in x, and whether it can decelerate before leaving the viewport. The main engine would be firing nearly continuously during that deceleration, so I'm checking the stopping distance at full thrust.

I'm checking whether the lander could drift past the viewport edge after a long free fall from an upward start, since the lateral stopping distance comes out around 0.12 to 0.2 and x could peak near 0.8. The heuristic doesn't guard against that well, so I'm considering making the hover target grow with |x| so the engine fires earlier and keeps the lander higher while it is off-center.

I'm weighing whether to account for the absolute horizontal velocity in the hover target, or to simply raise the gain on |x|, since the lateral drift is what pushes the lander toward the viewport edge in the extreme cases. That would make the engine fire earlier when it is off-center and keep it higher, though it adds complexity to encode |vx| with tanh steps.

I'm checking whether raising the hover target with |x| would make the engine fire earlier when the lander is off-center, since right now it only starts firing once vertical speed drops well below the target.

I'm checking the firing threshold against the suicide-burn picture: starting around y≈1.0 with vy≈-8 m/s, the lander still drops roughly 0.36 before the burn stops it, which is consistent with my earlier numbers but leaves a thin margin.

I'm checking how fast the lander's vertical speed has to change to track the hover-target line near the top of the descent, and finding that the available thrust falls just short of what's needed. So the lander will lag behind the target and keep firing until it catches up at a lower height.

I'm redoing the dynamics: without firing, vertical speed drops about 0.0267 per step, and with the engine on it rises about 0.02, so the engine can only partly track the descent target near the top. That puts the crossover near t≈21 steps, where the lander catches the line at about y≈0.58, and I'm working out how the duty cycle behaves from there.

Checking the firing fraction: a duty cycle of about 0.9 near y≈0.58, falling to about 0.62 at the ground, so the hover law is feasible, though the margins are thin at the start of the burn, and an upward initial velocity follows the same free-fall-then-burn pattern.

I'm thinking about making the descent gentler by having the hover target pull the lander down at half the current rate, so it reaches the ground at a slow touchdown speed and leaves more steps for lateral correction with the engine firing more often.

I'm weighing a gentler descent law, with the vertical-speed gain raised to 1.0, which would slow touchdown and give the engine more chances to correct lateral drift. The catch is that the hover term would then dominate the attitude term in the argmax, so the tilt correction could be suppressed unless the angle error grows fairly large.

Checking whether the modified gains still leave the attitude correction a chance: hover_todo should sit near its threshold during tracking, so corrections for tilt get interleaved with the hover decisions.

I'm going to make the attitude term count double in the priority comparison, so a tilted lander gets corrected even while the hover term is large during the fast initial fall. With that scaling, the angle correction becomes the difference between the target and the current angle minus twice the angular rate, and I'm keeping a deadband of 0.05 rad before it fires.

I'm settling on a side-engine priority that halves the deadband, which will make the side thrusters fire more often and leave the main engine's duty cycle a bit lower than the descent law assumes. The bang-bang behavior should push the hover term back up to compensate.

I'm settling the lateral loop next, setting the target tilt as a function of horizontal position and velocity, and checking how the firing duty cycle affects how quickly the lander damps sideways drift.

I'm checking the lateral dynamics: the horizontal acceleration scales with the tilt times the firing fraction, so the damping ratio depends on how often the engine fires.

I'm working out the lateral damping: the horizontal acceleration scales with the tilt times the firing fraction, so with the engine firing about 70% of the time the position error decays very slowly, on the order of 200 steps. That's still workable within the 1000-step budget alongside the descent.

I'm settling the position gain at 1.0 on x, which should drop the slow lateral time constant to roughly 100 steps and give enough margin to reach touchdown with |x| under 0.2.

I'm settling on angle_targ = x + vx, letting the attitude loop lag a bit, and checking that the position gain of 1.0 doesn't make the lateral loop oscillate. The lander should start decelerating once vx is large enough relative to x, and I'm checking whether it stops before reaching the pad edge.

I'm estimating the damping for a position-plus-velocity angle target, with the attitude loop's lag of about 40 steps and the deadband adding phase delay. The lateral acceleration is proportional to the tilt times the firing fraction, so I'm checking the open-loop crossover frequency to see whether the gains stay stable.

I'm estimating the loop gain for the lateral controller: with the position-plus-velocity angle target and firing fraction near 0.7, the gain at ω≈0.03 comes out around 1.6, so the crossover sits in the range where the attitude lag starts to matter.

I'm estimating the crossover for the lower-gain version, where the lateral loop comes out near 0.02 rad per step and the phase margin looks a bit better.

I'm checking whether a steeper attitude loop would shorten the lag: with the angle target set to the full error rather than half of it, the switching line tightens to about 20 steps, and I want to verify the stopping distance at a large tilt error.

I'm checking the overshoot of the attitude loop against the deadband, and the stopping distance at a large tilt error still works out to about 0.075 rad. I'll switch the attitude target to the full error minus the angular rate, which tightens the switching line so the lag drops to about 20 steps. The max angular deceleration is enough to follow that line near zero error.

I'm checking the side-engine torque now: the impulse is about 0.24 N·s, applied at a lever arm of roughly 0.4 to 0.47 from the center, and I want to confirm that number before relying on it.

I'm checking the torque from the side thruster: the impulse acts at a lever arm of about 0.47 and gives roughly +0.112 N·m. Estimating the body's inertia from its mass and dimensions, plus a bit from the legs, puts it near 0.95, so the angular kick works out to about 0.118 rad/s.

I'm settling the lateral target as a saturating function of position plus a scaled velocity term, with the angle clipped to about 0.4 rad, and I'm checking whether a position gain of 1.0 keeps the lander within the pad while the attitude loop's lag stays manageable.

I'm trying a tilt target of 1.5x plus 1.5 times the horizontal velocity, since that makes the lander cruise with vx equal to minus x and the slow mode drops to about 100 steps. The gain is higher, so the crossover and phase margin need checking.

I'm weighing a position gain of 1.0 on x against the 1.5 on velocity, since the cruise speed then drops to x/1.5 and the slow mode stretches to about 150 steps. I'm checking whether the deadband and the ±0.4 clip add enough delay to matter.

I'm settling on a tilt target of 1.5 times position plus 1.5 times horizontal velocity, clipped to ±0.4 rad, since that makes the lander cruise with vx equal to minus x. The gain is higher, so I'm checking the trade-off against the lateral time constant and the margin that remains.

I'm now weighing a fast fallback: if the firing fraction drops when the hover target is low, lateral control weakens, so the engine should also fire enough to keep sideways correction working during the early descent.

I'm now considering whether to raise the hover target to about 1.0 times the horizontal offset, which would give a staircase that saturates near 0.6.

I'm weighing a hover target of about 0.6 times the horizontal offset, capped near 0.6, so the lander hovers lower when it's close to the pad. I'm checking whether that still leaves enough altitude for the lateral correction to work during the final descent.

I'm weighing the descent law against the angle target: the hover command sits near a 0.05 threshold while the tilt error is still above that, so the side engine tends to win priority during the early part of the descent. I'm checking whether the main engine still gets enough duty to track the hover target when the angle loop is active.

I'm settling the vertical loop so the hover command only wins when the angle error is small, then checking that the main engine still gets enough duty. On touchdown I'm weighing whether to leave the engines idle, since the lander has to come to rest for the episode to count as landed.

I'm working out where the lander's legs sit relative to the body at rest, since the resting height decides whether the leg contacts gate the engine logic.

I'm working out where the leg boxes end up relative to the lander body at rest: each leg's center sits about 0.6 below the body and 0.67 to the side, and its lowest point depends on the joint angle.

I'm estimating where the legs end up at rest: each leg hangs about 0.6 below the body, so the lander's center sits roughly 0.8 above the ground and the observed y comes out near +0.03. That puts the hover target close to zero at the pad, so the vertical loop should stay quiet once the lander is down.

I'm checking the final-descent case: if the legs are in contact and the engines stay idle, the lander should come to rest, and I'm confirming that contact doesn't flicker on the pad.

I'm weighing a hover target of about 1.0 times the horizontal offset instead, which would make the lander center itself before descending. That delays the final descent until it's near the pad, though the lateral loop should still respond fine. I'm also noting that when the lander is tilted at 0.4 rad, the vertical thrust drops to about 0.92 of its value, so the duty cycle will shift.

I'm now checking a staircase for the hover target that saturates around 0.6, since a coefficient of 0.8 looks like a reasonable middle ground. I'm also wondering whether a tanh-based step with about ten units of steepness would keep the transition sharp enough across the pad edge.

I'm checking the staircase's output at small values of x: at x=0.1 the sum comes to about 0.057, and I'm about to work out what it gives at x=0.15.

I'm checking the staircase's values across the range, which climb from about 0.1 at x=0.15 to roughly 0.2 at 0.2 and keep rising toward the saturation point.

I'm defining the first hidden unit as a tanh of position plus 1.5 times horizontal velocity, scaled so it sets the angle target, which comes to 0.4 times that unit.

I'm writing out the remaining hidden units as a set of tanh terms, with the position-based ones split into pairs for each side of the pad.

I'm writing the second layer's weights: the angle-target unit combines with the lateral tilt term to set the first output, and I'm starting on the hover-target unit next.

I'm wiring the third layer's output weights now: the second-layer units feed the leg-contact term and the angle and hover signals, and I'm starting with the first logit from the hover-related unit.

I'm weighing the third layer's output weights: the first logit takes the leg-contact term and the angle signal, and the second takes the hover signal, with a small threshold on the angle check.

I'm checking the sign convention for the angle observation and the torque direction, and confirming that a positive angular velocity means counterclockwise rotation.

Now I'm checking the sign of the first-layer angle unit: the angle target minus the current tilt and angular velocity, with the tilt term passed through tanh.

Now I'm setting the weights for the first-layer units: the angle-related unit gets 2.5 on position and 3.75 on velocity, and the staircase units use steep tanh terms on the horizontal offset with offsets of -1.5, -3.5 and -5.5.

Still writing the weight matrix...

I'm fixing the remaining hidden-layer weights: the second-layer bias goes to zero except for the hover unit at 0.12, and the unused units stay at zero. I'm also setting the third-layer output weights so the first logit combines the leg-contact term with the angle signal, and the second and third pick up the hover and angle units.

Now I'm simulating the first step: starting at x=0 with vx=0.5 and vy=-0.3, the angle target comes out around 0.38, which puts the angle error near 0.43. That pushes the first logit to about 0.21, while the hover logit stays negative, so the left engine fires.

Working through the timing now: vertical speed keeps dropping, and the main engine should fire once the hover target lags far enough below the lander, around 14 steps in, with the tilt still near 0.25.

I'm checking how the duty cycle plays out once the lander has caught up to the descent line, since it needs roughly 90% main-engine thrust at that height.

I'm settling the timing for the descent: vertical correction over roughly 89 steps and lateral over about 100, with touchdown somewhere around steps 300 to 400. At contact the vertical speed should be gentle, around -0.4 m/s, and I'm checking whether the lander could instead stall above the ground where the hover target sits.

I'm checking that the hover target stays above the ground until the lateral error is small, so the lander only touches down once x is within about 0.15 of the pad.

I'm checking whether a leg could touch down on the flat ground at x≈0.25, outside the pad, since the vertical descent might settle faster than the lateral correction. The hover target should keep the lander above the ground while x is still large, so it waits there until the lateral error shrinks.

I'm checking that touchdown happens at |x| under about 0.15, since the vertical lag keeps the lander above the ground until the lateral error has shrunk. I'm also considering whether to raise the hover target gain to 1.0 to tighten that coupling.

I'm settling on a hover-target coefficient of 1.0 instead of 0.8, which tightens the coupling so the lander holds above the ground until its lateral error is small. That means the bias on the second hidden unit becomes 0.15, with the staircase weights at 0.025 on the hover unit.

I'm checking what happens at high altitude in free fall, where the vertical speed is large and negative, to see how the hover target behaves there.

I'm checking how the lander behaves at high altitude in free fall, where a large negative vertical speed pushes the hover target so the main engine takes priority over attitude correction.

I'm looking at how the side engine's application point depends on the lander's tilt, since the offset is not a fixed point on the rigid body.

I'm checking the side engine's application point: it sits along the lander's side axis plus a tilt-dependent offset, so it isn't a fixed point on the rigid body and the torque deviates slightly, which the attitude loop can absorb. Next I'm confirming the lateral push direction for action 1, which should push left when the target angle is increasing.

I'm considering the terrain outside the pad: if the lander drifts to |x| around 0.6 to 0.8 at low altitude, the hover target still keeps it above the ground, since the terrain there stays low. I'm also noting that the lander leaving the viewport at |x| ≥ 1 is an edge case to keep in mind.

Now I'm checking the vertical descent law near touchdown: the target is the hover height minus a fixed margin, so at a height of 0.1 the commanded vertical speed is about -0.1 obs, roughly -0.75 m/s, and I need to see how that tapers as the lander nears 0.03.

Now I'm checking the vertical touchdown speed: around -0.5 m/s at contact should be gentle enough for the legs, and I'm not worried about the sign of y at contact. Next I'm looking at whether the angle loop's switching line holds up, since it should trigger once the angle error exceeds the angular-velocity term by more than 0.05.

Now I'm filling in the first-layer weights for the state inputs: x gets a positive term plus a block of large terms, y and vy get small negative terms, and the angle and angular velocity feed in with negative weights.

Now I'm writing out the remaining weight matrices: the first layer's lander-state and leg-contact rows, the second layer's hover and angle connections with the 0.15 bias on the hover unit, and the third layer's output mapping.

I'm confirming that the hidden units with zero incoming weights and zero bias output exactly zero, so the third-layer rows for those units can be left alone.

I'm checking the rounding in the tanh terms and the shape of the hover-height term at high speed, where the compression is only about 5%, so it's fine to leave as is.

I'm checking whether the staircase terms still cancel out at the edges: at x around 0.15 the hover units add up to roughly -4, so the hover target drops but stays above the ground.

I'm rechecking the hover target's value at x=0.15: the staircase terms sum to about -4, which gives a smaller value than my earlier estimate of roughly 0.102, so I need to recompute it.

Checking the arithmetic for the hover target at x=0.15: the staircase terms sum to about -4.96, which puts the target at roughly 0.104, so the earlier figure holds. The hover target is close to |x| minus 0.05 across the middle range and drops to about 0.02 at x=0. I'm also confirming the leg contribution through the output weight, which comes out near 0.025.

I'm checking whether a leg can touch down while the lander still needs correction, such as on a slope outside the pad around |x| of 0.3 to 0.4, since the leg gate currently assumes any contact is a landing.

I'm checking the terrain near the pad: the smoothed heights of the outer chunks could sit slightly above or below the pad level, so at |x| around 0.4 the ground may rise a little above the pad. With the hover target at about 0.15 to 0.35 across that range, the lander should still stay above it. I'm also noting that a landing just outside |x|≈0.2 would count as a failure, though not a crash.

I'm checking whether the greedy policy can ever rest with the legs in contact and a nonzero action: the leg term is about 0.32 while the angle term stays near 0.05 at small x, so it should settle at zero.

I'm pinning the hovering down to specific weights: the main-engine output bias is the largest and favors firing by default, and the vertical-speed row of the first layer feeds that logit strongly. The trace fits this, with the main engine firing on about 58% of steps, roughly the duty cycle needed to balance gravity, while the altitude row is weak and gives no pull toward descending.

Now I'm writing out the first-layer weight rows for the state inputs, starting with the main hover and angle terms.

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the weight rows...

Still writing the weight rows...

Still working through the lateral gain: I'm settling on 3.75 for both the angle and angular-velocity terms, then checking whether the phase margin holds when the main-engine duty drops to around 0.3.

Checking the lateral gain at a lower main-engine duty: with the engine firing about 30% of the time, the phase margin still comes out near 43 degrees, so the loop stays stable.

