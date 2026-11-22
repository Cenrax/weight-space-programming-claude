I'm working out why the network fails, pinning it to the trace: the main engine fires on about 58% of steps, the lander climbs from y 1.1 to 1.7 with positive average vertical velocity, and it drifts sideways to x 0.6 and stays there, so it hovers instead of landing.

Now I'm moving on to the fix: a hand-written heuristic controller, the kind in lunar_lander.py, to be built into the network's weights since they can be set from scratch. The engine's default bias is highest, so it fires whenever vertical speed dips slightly, which is why the lander keeps climbing.

Still working through the heuristic's branch logic, which is where the hover-versus-tilt choice gets decided.

Next I'm writing out the controller's logits: a baseline of zero for doing nothing, the left and right engines driven by the sign of the angle error, and the main engine driven by the hover error. The main engine should only win when the hover error outweighs the angle error, which argmax over those logits can express.

Now I'm checking whether the argmax over those logits can reproduce the heuristic's "hover beats angle" comparison, since the same scale and thresholds on each logit would make the main engine win exactly when the hover error exceeds the angle error.

Now I'm checking the tanh-based approximations of the clipping and the absolute value, since tanh can soften the angle target's ±0.4 limit but |x| won't come out of it directly.

Now I'm checking whether a sum of tanh units can stand in for the absolute value, since a symmetric shape like that would cancel out rather than fold the negative side up.

Now I'm estimating the lander's mass and the horizontal velocity its initial random push can produce, converting it into the observation units the trace uses, which puts the starting vx around 0.6 to 0.9.

Now I'm estimating the starting horizontal velocity: the lander falls about 1.37 seconds under gravity, and with up to roughly 4.5 m/s of sideways push that drift comes to about 0.6 in observation units. So the controller has to cancel horizontal velocity hard, and the heuristic does that by setting the angle target to 0.5x + vx.

I'm settling on the legs-contact override: once the feet touch, the side engines should stop and the main engine should only fire if the fall speed is high. I'm starting to work out how to express that switch in the network, which is the part I'm still designing.

I'm settling on how to handle the legs-contact case, since a side engine firing on the ground could tip the lander over. One option is to push large negative weights from the legs input onto the two side-engine logits so only the nothing or main-engine options can win once the feet touch, and then adjust the main engine's hover term so it fires only on a fast fall.

I'm now considering how legs contact should suppress the |x| term in the main engine's logit, since on the ground a small positive hover error from an off-center x could make the main engine fire and lift the lander back off.

I'm weighing whether to cut all engines once the legs touch, dropping the main-engine firing on a fast fall, but that leaves a hard touchdown unchecked and could still end in a crash on the body.

I'm settling on keeping the side engines off once the legs touch and letting the main engine fire only on a fast fall, since a bounce after cutting engines is the remaining risk I'm still weighing.

I'm trying to gate the main engine's logit so the air-time hover term is suppressed when the legs touch, with a separate vertical-speed term for the ground case. Adding that term unconditionally would also change the in-air behavior, so the gating has to keep the two cases apart.

I'm working out how to gate the main engine's logit between the air and ground cases, using two legs-dependent tanh units that saturate so that one term is active in the air and the other on the ground. The open question is whether saturating those units will distort the argmax comparison against the angle error.

I'm working out the logit for the main engine and the side engines in the gated design, using monotonic tanh terms so the argmax comparison is preserved, with legs contact pushing the side-engine and hover logits down.

Now I'm checking the gating for the main engine's logit: adding a constant to its bias would cancel the air-case offset, but then the ground case would need its own comparison against the baseline, and I'm working out whether those two cases can both come out right from one bias.

I'm checking whether two legs-gated terms can tell apart air and ground: one saturated term for the tilt and hover logits, and a second that stays near minus one in the air. Summing both lets the main engine's logit cancel out in the air and in some cases reduce to a vertical-speed test on the ground. The problem is that adding the two legs inputs with the same weight pushes the unit to saturation when both legs touch, so I'm looking for a way to avoid that.

Now I'm sketching the first layer: a clipped angle target built from a tanh of (0.5x + vx) scaled by 0.4, plus raw linear features for the rest of the controller.

Still weighing how to scale the raw linear features, since tanh compresses inputs near ±1.5 and that could shift the gains, so I'm considering smaller weights with a later amplification.

I'm checking how to clear the unused weights, since zeroing one column of W2 means touching all 64 rows, and whole-row edits for every unit would be a lot of numbers to write out.

I'm looking at the unused layer-1 units, and I'm considering zeroing their input weights and biases so they output nothing, which would make their rows in the second weight matrix irrelevant without touching all 64 of them.

Now I'm zeroing out the unused layer-1 units by replacing all of W1's used rows and b1 outright, which is far cheaper than editing columns one weight at a time. The same trick carries into layer 2: I only need to rewrite the rows for units that actually feed in, plus the full bias vector, so the unused outputs come out as exactly zero.

Still writing out the weight matrices for the controller...

Still working out the first layer, giving the first few hidden units simple tanh-of-linear forms with small gains so their outputs stay in the near-linear range.

Still working out the first layer's velocity unit, since compressing vy with tanh would weaken the braking when the lander falls fast.

Still working out how to get the |x| term for the hover target, since a single tanh can't produce the two-sided shape I need, and I'm considering dropping it in favor of a constant offset.

Still working out the |x| term, since I want a step-like gate: two tanh units on the x feature that each flip near a threshold, so their sum is near zero only when the lander is close to the pad center.

I'm now looking at building the |x| term from two layer-1 tanh units, since a single tanh can't produce the two-sided shape, and the pair would have to feed into the layer-2 hover argument.

Checking whether a pair of tanh units with opposite signs and a shared offset can approximate |x|: at x=0 the sum is at its lowest, and it levels off at both large positive and negative x, so I'm shaping it into a soft absolute-value bump.

Checking the |x| bump at x=0.2 with c=0.5 and a=2, the shifted value comes out around 0.11, so the smooth absolute-value shape is holding up near zero.

Checking whether the |x| term is worth including at all, since the saturating approximation only lands near 0.08 for small x and the extra layer-1 units might not pay for themselves.

I'm working out the |x| term as a pair of layer-1 tanh units, and I'm weighing whether a simpler constant hover target would be enough. I'm keeping the |x| term for now, since raising the hover target when the lander is far from the pad should give more main-engine thrust for horizontal movement, and the lander will hover at a slightly higher altitude while it drifts over. Now I'm turning to the leg inputs.

Still working out the leg inputs: a tanh over the two contact flags gives a gate that is near 1 whenever either leg touches, and in that case the angle target drops to zero and the hover target falls to minus half the vertical speed.

Still checking the gain choice: S=2 keeps the hover and angle arguments out of deep saturation, and the shared tanh form keeps the four logits comparable. Now I'm handling the leg-contact case, where the side-engine and air-hover units get pushed strongly negative so their logits drop out.

Still checking the logit math: with the leg gate, the air case reduces to the hover term alone, and I'm now working through the ground case.

Still checking the logit math: on the ground, the hover logit reduces to a vertical-speed test, and the two side-engine logits are pushed to -A so they never win.

Now I'm listing the layer-1 units: one for the angle target, two for the |x| pieces, one for the leg-contact gate, and the rest as near-linear features. Next I'm writing the angle target, a, from the clipped angle target minus the current angle, scaled by half.

Still checking the heuristic's gains against the actual controller code before I commit to the weights.

Still checking the heuristic's angle target against the controller code, since it steers toward the center with the horizontal position and speed.

Still checking the heuristic's gains against the controller code, since the horizon hover target and the leg-contact override both feed into the weights.

Still checking the heuristic's sign convention against the controller code, since the angle target points toward the center and the thrust direction depends on how the tilt is signed.

Still checking the sign of the thrust against the engine's impulse direction, since the side engine's push has to point the right way for the lander's tilt.

Checking the sign of the torque from the left engine: pushing left above the center gives a counterclockwise spin, so positive angle_todo correctly maps to action 1. Now I'm turning to the observation's angular velocity scaling.

Now I'm settling the angle term as 0.2 times the first tilt unit, minus half the angle unit and the angular velocity unit. I'm also wondering whether the heuristic's reported success rate is good enough, and whether a slightly stronger horizontal gain would reduce the landing offset, though I can't check that without running it.

I'm checking whether the heuristic's gains hold up, and I'm considering whether to nudge the horizontal gain a little, though I'll mostly stay close to the known-good controller. I'm also thinking about shrinking the input weights on the near-linear units and compensating in layer 2, so the tanh compression matters less.

I'm setting the second-layer gain to 2 so the hover and angle arguments stay out of deep saturation, and I'm still working out how large the gating weight should be.

Still working out the layer-2 weights: the first unit combines the a-term with the two tilt units, and I'm picking its coefficients so it stays close to linear.

Writing layer-2 weights...

Still writing layer-2 weights...

Checking the output logits for the air case, the hover logit matches the heuristic's sign. On the ground, the side-engine logits sink to about minus one while the hover logit tracks vertical speed.

Now I'm checking the |x| approximation: the two tanh units with offsets ±0.5 approximate the absolute value, and scaling that by 0.55 and half gives a 0.275 weight on each unit plus a constant of about 0.254.

Still checking the hover target at the start state: with the lander at height 1.4 and falling at 0.5, the two |x| units cancel to roughly zero, so the hover term comes down to the height and vertical speed.

Checking the falling case now: at the start state the hover logit comes out negative, so the main engine stays off, which matches what the heuristic does. I'm working out how fast the lander falls from rest under gravity, converting the observation units back to meters per second to see roughly where it would reach the ground.

Now I'm estimating how fast the lander actually accelerates: each main-engine impulse works out to roughly 0.39 m/s of velocity change per step, about 19 m/s² against gravity's 10, so the thrust comfortably outweighs falling.

Working out the lander's mass from its polygon: the body area comes to about 0.96 square units, which puts the mass near 4.8, and I'm about to add the leg contribution.

Now I'm checking the initial random force against the observed velocities: the step-zero trace shows vy near -0.53, which is much larger than gravity alone would give, so the impulse must account for most of it.

Working through the clipped angle target now, checking how closely the approximation tracks the exact value as the horizontal signal grows.

Now I'm weighing a sharper version of the angle target, since the plain clip softens the value too much at larger horizontal signals, though a stronger gain would also raise the small-signal slope.

I'm weighing whether a higher gain would help the lateral response, since tilt only produces horizontal thrust when the main engine fires, though it could also cause oscillation. I'm considering a sharper clip, scaling the tanh so the maximum tilt stays near 0.4 rad while the small-signal gain rises a little.

Still settling the clip gain: I'm leaning toward a slightly sharper tilt target, with the horizontal weights set near 1.4 and 2.8, so the lateral response stays close to the heuristic's. I'm also wondering whether the box2d body ever goes to sleep at rest, which could stall the controller.

Checking whether the position gain could be raised a little for better x precision, using the lateral dynamics to estimate how strongly the tilt moves the lander sideways.

Now I'm working out the lateral dynamics: the horizontal position's rate of change is half the horizontal velocity, and the tilt-driven acceleration gives a second-order relation that comes out to about -0.45 times the position-plus-velocity combination.

Now I'm checking the slow mode of the horizontal dynamics, which decays over about 3.3 seconds, and estimating how long the descent from height 1.4 takes.

Checking the horizontal gain now: raising the position term to 0.7 would speed up the lateral correction, with the characteristic roots moving to about -0.47 and -1.32, so the lander should re-center faster than with the current gain.

I'm settling on a slightly larger position gain of 0.6, so the clip becomes tanh(1.68x + 2.8vx) with the lateral terms scaled to match.

Now I'm settling the layer-2 coefficients for the angle terms: the angle unit gets -2.0 and +2.0, the angular velocity unit gets -4.0 and +4.0, and the clipped-tilt unit gets 0.4.

Still writing layer-2 weights...

Still writing layer-2 weights...

Setting the remaining first-layer weights: the position and velocity inputs feed only the units I've chosen, and the biases for the two ground-contact units get a small negative offset.

Still writing the layer-2 weight rows...

Still filling in the layer-2 rows, and the unused units beyond the first four stay at zero.

Still writing the output layer...

Still working out the touchdown behavior: near the ground, the descent slows and the main engine cushions it, so the question is where the legs actually make contact.

Working out where the legs actually touch down: the leg centers sit about 0.6 below the lander's center, so the contact height depends on that offset as well as the observed height.

Working out the touchdown threshold now: the legs likely make contact near y ≈ 0.03, where the descent speed is only around 0.3 m/s, and the bang-bang rule fires the main engine once the sink rate exceeds roughly y plus 0.1.

Checking the touchdown threshold against the heuristic: the main engine only fires below about -0.13 in vertical speed, roughly -1 m/s, which the leg springs can absorb. The lateral approximation is a little off at x=0.1, but the difference is small. With the ±0.05 deadband, the hover height should settle near the target minus the descent term, which looks acceptable.

Checking whether the lander can leave the screen sideways before the descent control starts braking: on the first steps the main engine stays off, so there is no lateral thrust yet.

Now I'm checking how fast the vertical velocity changes during free fall: it drops by roughly 1.3 per second, so after a second the descent is much steeper than the current -0.5.

Checking when the descent control switches on: at about half a second, the vertical speed is near -1.2 while the height has dropped to about 0.93, so the main engine should start firing.

Still working out the opening descent: the engine should start firing around t≈0.4 s, near y≈1.05 with vy≈-1.0, and then braking takes the lander down to about y≈0.5. Side engines may take priority over the main engine while the angle error is large.

I'm checking whether the lander can drift too far sideways before the main engine fires, estimating the lateral deceleration once it does, and concluding the maximum horizontal travel stays around 0.4 to 0.45, well inside the screen.

Checking the output against the trace, the lander never leaves its hover: the main engine fires on about 58% of steps and the height climbs from 1.1 to 1.7. I'm also confirming the engine starts near 0.4 seconds and the sideways travel stays around 0.4 to 0.45, which is well inside the screen.

Now I'm writing out the weight rows for the network's first layer, starting with row 0 for the x input, where the main feature weights go.

Still writing the first-layer weight rows...

Still writing the first-layer bias and layer-2 weight rows...

Still writing the layer-2 and output weight rows...

Still working out the first-layer bias values for the two ground-contact units, checking how their tanh outputs respond to the horizontal position.

Still working out the remaining layer-2 weights for the angle and ground-contact units, checking the bias and tanh symmetry so the |x| estimate holds.

Still working out the hidden-layer weights and settling how the extra velocity damping affects the horizontal correction.

