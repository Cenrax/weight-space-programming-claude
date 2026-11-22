The network is hovering: it fires the main engine too often, so altitude stays around 1.1 to 1.4 and never drops. Action 2 gets chosen 581 times, with a net upward drift and some sideways drift toward x=0.55. That points to a biased main-engine logit, so I'll look at correcting that bias in the weights.

Now I'm sketching a hand-crafted controller for the network. It would steer the angle toward the center, keep the target height tied to the horizontal offset, and only fire the main engine when hovering is needed.

Working out how to approximate the absolute value of the horizontal offset with tanh units, since tanh is odd and can't produce |x| directly.

Now I'm looking at how to get |x| out of tanh units, since tanh is odd and can't produce an absolute value directly. One option is to drop hover_targ and use a constant, though the lander would then descend even when it's far from the pad.

I'm still stuck on getting |x| out of tanh units, since tanh is odd and a ramp needs piecewise-linear shaping. I'm considering combining a sign-like unit with a near-linear one in the next layer, though a product term doesn't come out of that directly.

I'm trying to get |x| out of tanh units: a difference of two shifted tanh units gives a bump that is high near x=0 and falls off at larger |x|, which is close to the inverted shape I need.

I'm working out a way to get the absolute value of the horizontal offset from tanh units: the difference of two shifted tanh terms gives a bump that drops as |x| grows, which is roughly the negated shape I need to subtract from the target height.

I'm weighing whether the |x| term in the hover target is worth the extra units, since without it the lander would descend straight down even when it's far from the pad, and the horizontal correction would depend only on tilting with the main engine.

I'm working through how the velocity term sets the descent rate: with the hover target at zero, the controller only fires the main engine once the vertical velocity drops below roughly the negative of the height minus a margin, so the lander settles into a slow exponential approach, and I'm trying to express that relation in the scaled observation units.

I'm checking whether dropping the hover target would be acceptable: with it at zero, the descent rate would just scale with height, and the lander would settle in roughly 90 steps, though it might drift off the pad if the initial random push leaves it with sideways velocity.

Now I'm checking the scale of the horizontal drift: with a lander mass around 4.5 and a random one-step push of about 1000 N, the initial sideways velocity would be several m/s, which maps to an observation of roughly 0.9 at most.

Checking how far the lander drifts horizontally: with about 0.6 of sideways velocity, it moves roughly 0.006 per step, so it leaves the pad within about 100 steps unless horizontal control acts in that window. The heuristic's hover target of 0.55|x| only lifts the lander a little when it's near the center, so I'm wondering how reliably it lands on the pad.

Now I'm settling on a plan for the decision logic: fire the main engine when the hover need beats the angle need, otherwise fire a side engine to correct the tilt, and otherwise do nothing. I'm considering a logit design where the side-engine preference grows with how far the angle target is from zero.

Now I'm setting up the decision rule as a set of logits, with the side-engine terms depending on the sign of the angle target and the main-engine term on the hover target. With equal gains, the argmax reproduces the heuristic's priority order. Next I'm writing out the angle and hover target formulas.

Now I'm settling on how the layers divide the work: the first layer computes the features, and the second layer stays roughly linear so the output logits can be combined from them with clipping and absolute value handled along the way.

Now I'm settling on how to pass the features through the second layer: tanh with a small scale keeps it nearly linear, and I'll compensate with larger output weights. The leg-contact override, clipping, and absolute value still need handling, so I'm working out how to fit those in.

Now I'm trying to clip the angle target to ±0.4 using tanh: scaling (0.5x + vx) by a gain of 2 gives a smooth saturation that's close enough.

Now I'm working out the soft clip for the angle target: a tanh of 1.25x + 2.5vx scaled by 0.4, so it saturates near ±0.4 without a hard cutoff.

Now I'm setting the angle term as a tanh unit scaled by 0.2, with the linear part of the angle and angular velocity errors fed through a second tanh unit at gain 1.

Now I'm settling the angle term as a near-linear tanh unit, with the soft-clipped target feeding in at a smaller weight than the angle and angular-velocity errors.

I'm weighing whether to drop the leg-contact override into the logits instead of the layer-2 tanh, since pushing the pre-activation negative would saturate toward -1 rather than zero. Setting the angle term to zero and the hover term to the negative vertical velocity when the legs touch looks like the cleaner route.

I'm checking the leg-contact case: once a leg touches, the vertical velocity is negative, so the hover target becomes positive and the main engine would fire to cushion the landing, while the lander's height sits just above the pad.

Checking whether the leg-contact override really matters: once the legs touch, y is already close to zero, so the hover target is small and mostly comes from the vertical velocity. The override mainly stops the side engines from firing on the angle term after touchdown.

I'm working out how to suppress the main-engine term and the side-engine terms once a leg touches, so the lander stays on the ground and can fall asleep instead of lifting off.

I'm weighing whether the leg-contact override should go into the logits rather than the layer-2 tanh. Once a leg touches, the y-based hover term could come out slightly positive and keep the main engine firing, so I'm considering subtracting a term proportional to the leg contact from the hover logit to cancel it, while still letting the vertical velocity drive cushioning.

I'm weighing whether to drop the main-engine firing once a leg touches, since a touchdown at modest speed should be survivable and a lingering thrust could lift the lander back off.

I'm weighing whether to keep the main engine firing for a few frames right at touchdown, since the impulse from that could cushion a leg hitting at about 1.1 m/s, though it might also lift the lander back off the ground.

Now I'm weighing a fix for the main engine right at touchdown: a soft penalty on its logit when a leg is in contact, so it can still cushion a hard landing without lifting the lander back off.

I'm weighing whether a soft penalty on the leg-contact logits would be enough, or whether fully suppressing all engines on contact is cleaner. Even with a modest cushion the main engine could still fire after touchdown and keep the lander from settling, so I'm leaning toward a large suppression on contact.

I'm going with a moderate penalty on the hover logit when a leg is in contact, roughly 0.1 per leg, so a hard touchdown can still be cushioned while the lander doesn't keep lifting off. If the engines stay quiet after touchdown, the body should fall asleep within about half a second.

Now I'm checking whether the main engine keeps firing after a leg has settled. With hover_targ at most about 0.11, the controller fires only when vy drops below roughly hover_targ minus y minus 0.1, which gives a gentle descent near the ground. The open question is whether the thrust from firing is enough to actually hold that equilibrium, since the main engine adds only about 0.024 obs-units of vy per frame against gravity's pull.

Checking the descent rate: gravity alone adds about 0.027 obs-units of downward velocity per frame, so a fall from the top takes dozens of frames to reach any real speed, and the hover threshold will keep the main engine from letting it build up too much.

Now I'm estimating how far the lander falls under gravity: around 9.3 m from the pad, it would reach roughly 13.6 m/s before the engine has to brake it.

Now I'm checking the braking condition: the controller starts firing once the descent speed outruns the height-dependent threshold, and the stopping distance at about 9 m/s² still fits within the remaining height for most of the drop.

I'm checking the braking math now: the threshold velocity falls as the lander descends, and at v = -10 m/s from h = 8 m it drops faster than full thrust can slow the descent, so I'll track the motion forward with full thrust applied.

I'm working out the braking point by setting free-fall speed equal to the height-dependent threshold, which leads to a quadratic in h that I'm solving for where the engine has to start slowing the descent.

Now I'm checking the braking numbers against the threshold: the stopping distance is only about 3.4 m, but the threshold rises back toward zero as the lander gets lower, so braking should ease off before touchdown. I also note that the heuristic only fires the main engine when its hover demand beats the angle correction, so a tilted lander may not brake at all.

Now I'm checking the starting conditions: a random push gives the lander about 4.4 m/s of velocity in each axis, and for seed 0 it's moving roughly 2.9 m/s sideways and 4 m/s down. The heuristic would tilt the lander to counter that sideways drift, so the main engine gets a horizontal component, but only while it's firing.

Checking how the horizontal correction works from here: the lander has to tilt and keep the main engine firing, and I'm estimating the sideways acceleration that tilt gives in hover.

Now I'm working out the horizontal correction from the side engines, since the discrete impulses from those will be what steers the tilt back toward level.

Now I'm working out how to express |x| for the hover target using two tanh units, checking the values at x = 0, 0.5, and 1 to see how closely they match 0.55|x|.

Now I'm checking how a symmetric pair of tanh units behaves: their sum is even in x and equals -2·tanh(g·d) at the origin, so a single pair can't reproduce the linear 0.55|x| shape I want.

Now I'm checking the shape of the sum of the two tanh units with d=1 and g=1: the slope starts at zero at the origin and grows toward x=1, so it isn't yet linear.

Now I'm checking the shape of the bump near zero: the difference of the two tanh units is too flat for small |x|, so it only starts to rise once |x| passes about 0.2. I'm considering a steeper response, where the hover target stays near zero close to the center and climbs beyond that.

Now I'm looking at the abs(x) approximation again, since a single tanh pair can't make a linear |x|, and I'm considering a sign-based or max-style construction across two layers.

I'm trying to get an even function of x out of two tanh units, where a V-shape would come from a large enough g and d so that one unit saturates and the other ramps.

Now I'm checking the shape at a few more points: with d=0.5 and g=1.5, the values rise steadily from x=0.25 to x=0.75, so the curve is close to linear across that stretch.

Now I'm comparing the shape of this tanh-pair bump against 0.55|x|: it stays smaller near the pad and roughly matches farther out, so I'll try a scale factor of about 0.6.

I'm settling on the two layer-1 units, P and Q, and folding them into the hover target with a scale of 0.6. That gives a hover_todo that is linear in y and vy, with the P and Q terms carrying the horizontal shape. Next I'm checking the range of y to see whether the linear unit stays in a sensible regime.

Now I'm splitting the altitude and vertical-speed terms into separate units, so each one stays in its linear range.

Now I'm setting the angle target as a soft-clipped function of x and vx, with a scale factor of 0.4.

Now I'm setting the angle-correction unit as a single tanh of the tilt and its rate, and I'm settling on a gain of 1 for it. Next I'm adding a leg-contact unit that saturates when either leg touches the ground.

Still working out the layer-2 passthrough: I'm weighing whether to combine P and Q into one unit or keep them separate, and I'm settling on a uniform gain of 0.3 so the tanh compression stays small.

Next I'm setting the leg-contact override in the output layer: when a leg touches down, its passthrough value is about 0.29, and the weight on it has to be large enough to beat the angle correction term. I'm picking a coefficient of 10 so that small differences in the angle target still move the logits meaningfully.

I'm settling the leg override now: I'll gate the leg-contact unit through a second layer with a gain of 5 so it saturates to about 1 on contact, which lets the output weight be smaller. Next I'm deciding how to keep the other layer-2 units from leaking into the output, since their weights would otherwise all need explicit zeroing.

Now I'm thinking about replacing the W3 rows instead of editing all of W2, since that's far shorter: 64 lines of four numbers, and then only the designated layer-2 units need correct rows.

Now I'm weighing a different way to deal with the unused layer-2 units: zero out the first-layer units I don't need, so the designated layer-2 units only ever see the inputs I intend.

Now I'm working out how to zero out the non-designated units: that means replacing the eight rows of W1 and the bias b1, so only the designated layer-1 units produce output. After that, the remaining layer-2 units still need their W3 rows replaced to silence them, which adds roughly 64 more lines.

Deciding between two ways to zero out the unused units, I'm settling on the option that silences the non-designated layer-1 units first, since the other route still leaves their contributions in place.

I'm settling on a layout where non-designated layer-1 units are zeroed out, so only the intended units feed layer 2. That means replacing the W1 rows and b1, editing a handful of W2 entries and b2 entries for the designated units, and then overwriting all the W3 rows to silence the rest.

Now I'm weighing where the heuristic falls short: the lander can miss the pad if it comes in with too much sideways speed or too fast, and the evaluation needs |x| ≤ 0.2 at rest, so I'm looking at how much margin the hover shape leaves.

Now I'm checking the terrain outside the flat helipad zone, since past about |x| = 0.4 the ground can rise well above the pad, so hovering low there risks hitting a hill.

Now I'm checking the terrain past about |x| = 0.5, where the ground rises toward the edge of the flat pad zone, so hovering low there could clip a hill.

I'm checking whether hover_targ needs a larger gain, since the terrain near x of 0.5 to 0.6 can rise toward the lander's hover height. A gain of 0.8 would keep the target higher there, though it might lengthen the overall time, which I still need to verify against the limit.

Checking the timing of the initial drop: the lander would fall about 60 frames to reach hover height, drifting roughly 0.54 sideways on the way, and the controller only starts pushing back after that.

Now I'm checking whether a lander that drifts to about x=0.8 during the initial drop would run into terrain, since the ground there can rise well above the pad. The hover rule probably doesn't need to change: the drift only happens at full sideways speed, so it should be rare.

I'm checking whether a hover target of 0.4 at x = 0.6 keeps the lander clear of the hills, and expecting it to settle near y ≈ 0.3 with the main engine firing about half the time. I also want to confirm that the main engine still fires whenever the hover term outweighs the angle correction, since otherwise the side engine takes over.

Now I'm checking the logit comparison: the main engine, left, and right logits all depend on the hover and angle terms, so the heuristic's priority order carries over. I'm then considering an extra layer-2 unit to switch off the vertical term when a leg touches the ground.

I'm weighing whether a layer-2 unit gated by leg contact can cancel the vertical term only on touchdown, since the plain hover term would otherwise still apply there.

I'm checking the touchdown case: the override on contact should only fire the main engine when the descent speed is fast enough, and at about -2.2 m/s that cushion barely matters next to the simpler heuristic threshold.

I'm working out the leg-contact offset for the touchdown case: the lander's body centre sits about 0.6 above the pad, and the leg box corners set the lowest point, so I'm figuring out where that lands at rest.

I'm estimating the body's resting height, which should land near zero, and checking the touchdown case with a small negative offset. With the hover target at 0.04 and no vertical speed, the main engine logit comes out negative, so the lander stays off.

I'm checking the state before leg contact: with the lander just above the ground, the hover term still fires the main engine once descent speed gets past a small threshold, so touchdown lands at roughly 0.75 m/s. After that the legs should take the impact and the engines shut off.

Now I'm checking the leg joint limits and the collision at touchdown: the legs stop at their limit, so the lander should settle on the pad with body clearance over flat terrain. I expect the heuristic to land about the same way.

I'm checking the starting phase: at the top, with the lander around height 1.4 and sinking, the hover term is still negative, so the main engine stays off and the side engines handle the tilt. The real question is whether braking is strong enough from that height, so I'm working out the free-fall speed from about 9.3 m with a few m/s of initial descent.

Now I'm working out the free-fall speed from the top, where the intersection with the braking threshold lands at about h ≈ 6.7 m with v ≈ -8.3 m/s. I'm checking whether full braking from there stops the lander above the ground, and simulating the first half second of thrust to see how the speed and height change.

Now I'm checking the braking margin again: the tanh squashing makes the height term slightly weaker, so the main engine would fire a bit earlier, which is the safer direction. I'm thinking about whether to switch to a gain of 0.25 to make the response more linear.

I'm going to squash the height and velocity inputs with tanh(0.25·y) and tanh(0.25·vy), since that keeps their response close to linear over the range the lander actually reaches. That makes the hover term roughly -2·Y - 2·VY, and I'll need to check the weights in W3 to match. I still want to confirm the main-engine thrust magnitude before trusting those numbers.

Working out the main engine's vertical impulse from its power and the disp0 offset: with the angle at zero it averages about 1.73, ranging roughly 0.87 to 2.6, and I'm checking the lander mass next.

Now I'm working through the lander's polygon area with the shoelace formula, summing the cross terms around its six vertices to get the mass.

Now I'm totalling the polygon's area and the lander's mass from that, and working out how much the per-frame velocity change from the main engine beats gravity.

Now I'm working out the side engine's impulse and where it acts on the body, which gives a small lateral push plus some torque.

Working through the side engine's torque: with direction set to -1 the engine gives a counter-clockwise spin of about 0.14 rad/s per frame, which shows up as roughly 0.057 in the observed angular velocity.

Now I'm checking the direction of the side engine against the heuristic: with action 1 the engine pushes the angle in the direction the controller wants, so the sign works out.

Checking the direction of the side engine once more: firing action 1 pushes the lander left while applying torque that rotates it counter-clockwise, so the angle increases, which matches what the heuristic wants. Next I'm looking at how the main engine's thrust direction depends on the tilt.

I'm checking how the side engine's deadband interacts with its kick: a small angle error fires it once, and the resulting angular velocity can flip the sign of the control term, so the correction may overshoot in the other direction.

I'm checking the side-engine damping: the small angle error closes slowly, and the angle target goes to zero as the error shrinks, so the heuristic should settle without overshooting. Next I'm setting the angle target for the controller as 0.4·tanh(2.5·(0.5x + vx)) and testing it at a typical position of x=0.3 with no horizontal speed.

I'm checking how the target angle from the tanh term behaves at typical positions, and it comes out around 0.14, close to the original. The lateral term should damp the drift back toward center. I'm also thinking about whether the lander will land within the pad, since its horizontal position may still overshoot before the damping takes hold.

Now I'm checking the dead zone around the pad: at x=0.2 the hover term comes out to about 0.056, at x=0.3 about 0.118, and I'm computing where the curve goes at x=0.4 next.

Checking the time budget for the worst case: starting with a sideways speed of 0.9, the lander drifts out to about x≈0.8 within 120 frames and hovers around 0.5 to 0.6 in observed height. Hovering higher costs time but keeps the lateral control from the main engine available, so that trade-off seems acceptable.

Checking the time budget again: the lander's horizontal speed decays toward zero as the tilt target shrinks, so x closes in roughly exponentially, around 200 frames. Going from 0.8 to 0.2 takes about 277 frames, plus roughly 100 for the final descent, so the total stays well within the limit. Near x=0.2 the sideways speed is still about -0.1, and I'm keeping an eye on how that slows the final approach.

Now I'm checking the lateral dynamics: the tilt target follows 0.5x + vx, so the lander behaves like a damped oscillator pulling x toward zero. I'm estimating the per-frame lateral gain from full firing to get the damping constant.

Checking the lateral damping now: if the tilt tracks 0.5x + vx with a per-frame gain near 0.0004, the x motion is only lightly damped, so it would swing around the pad for a long time. I'm redoing that estimate to confirm whether it really is that underdamped.

I'm checking the lateral oscillation: if the damping is that weak, the lander could swing well past the pad before it settles. The hover height and the angle limit should keep the overshoot in check, but I need to redo the estimate of how much the tilt actually moves the lander sideways per frame.

Working through the lateral dynamics with the factor of 100 included, the x-motion comes out as a damped oscillator with a damping coefficient of about 0.04 and a stiffness near 0.0002, so the correction isn't as weak as I feared.

Checking whether the main engine's duty cycle holds up during the final descent, since the lander has to brake while still firing enough to stay on profile.

Now I'm settling on the side-engine damping and the angle target, then moving on to how the main engine's firing threshold interacts with the deadband.

Now I'm setting up the first hidden unit as a tanh of a weighted mix of x and vx, then scaling the angle and angular-velocity terms in the second unit with smaller weights so its output stays within a safer range.

Writing the layer-one weights for the hidden units...

Writing the second-layer weights now...

Writing the second-layer weights now, going column by column through the designated rows...

Working out the layer-three logits now: the angle correction comes from the first two hidden units, and I'm scaling them down with the layer-two weights before they feed the output.

Working out the logit expressions for the main-engine decision: angle_todo comes out to roughly 0.67·V0 + 6.67·V1, and hover_todo to about −0.4·(P+Q) − 0.5·y − 0.5·vy − 0.51, with P+Q read off V2 and y and vy read off V3 and V4.

Now I'm working out the logits for the main-engine decision, with the side-engine and hover terms scaled by 10 and a small offset subtracted.

I'm checking the logit for the hover decision at a landing position just off the pad, where the hover term and the contact term together come out near the firing threshold.

Now I'm weighing whether to raise the second-layer gain for the main engine's firing threshold, since at |x| near 0.4 the landed lander would otherwise keep firing. Lifting off and re-centering might even be a recovery path, though it risks tipping, so I'm leaning toward a smaller contact coefficient so it only fires when the pad is clearly missed.

Setting the second main-engine threshold to 1.5 means the cushion only fires at a fairly hard touchdown. I'm also wondering whether firing the main engine on a tilted first-leg contact could do harm, though it works the same way as the original heuristic. Next I need to consider whether Box2D puts the lander to sleep after it settles on the ground.

Checking the heuristic's angle target and how the main engine's firing threshold behaves on the ground.

Checking the heuristic's logic against my implementation: the angle target comes from the horizontal position and velocity, hover target scales with |x|, and the main engine fires only when the hover term beats the angle term and clears a small threshold.

Checking the tanh approximations now: the first unit's input scales as 1.25x + 2.5vx, so the angle target works out to the same linear mix as the heuristic. The second unit gives a small-signal estimate of -0.5θ - ω, and the angle correction comes to 0.2·U0 + 2·U1. Since V0 is roughly 0.3·U0, I can recover U0 from V0 by dividing by 0.3.

Now I'm converting the angle and hover expressions into the hidden-layer values, checking the tanh scaling and the 0.8Δ hover target.

Checking the hover expression now: the pieces P+Q, y and vy each map back to a hidden value through a scale factor, so the hover logit works out to roughly −1.33·V2 − 6.67·V3 − 6.67·V4 − 0.51.

Now I'm recomputing the output-layer offset for the hover logit, checking how the tanh compression at x=0 shifts the constant term.

Now I'm correcting the constant term so the hover logit comes out exactly zero at x=0, and checking how far the offset shifts the target when the lander is far from the pad.

Checking the hover-target constant at x=0.4: the clipped target comes out to a negative value, so the sign of that correction needs rechecking.

Checking the sign on the hover term: at x=0.4, P+Q is about -1.02, so -(P+Q) - 1.27 comes out negative. That means Δ has to be (P+Q) + 1.27 instead, which grows with |x| as it should.

I'm correcting the sign on the hover term: Δ should be (P+Q) + 1.27, which grows with |x|. That gives hover_todo = 0.4(P+Q) + 0.508 − 0.5y − 0.5vy, and I'm now carrying that into the logit.

Working through the constant term for the hover logit now: at x=0 the tanh compression gives about -4.85, so I'm setting the constant to 4.35 to keep the logit exact there. Checking x=0.4 next, the compressed hover value lands near a small positive target.

Now I'm checking the hover height at x=0.4 and the equilibrium point where the hover target and the firing threshold meet.

Now I'm checking whether a larger hover gain of 1.0 would be safer, since it would raise the hover target and make the lander correct faster near the edges.

Now I'm checking the hover gain at 1.0 against the target heights, which gives a slightly higher hover near the pad edges and a hover_todo built from half the Δ term, the half-weighted vertical and vertical-velocity terms, and a 0.635 offset.

Working through the x=0.2 and x=0.3 checks now to see whether the lander descends to the ground at those positions.

Checking whether a hover height around 0.03 at x=0.3 would still land the lander outside the pad, since the original heuristic gives a similar result.

I'm checking whether a steeper hover target near the pad edge would keep the lander from touching down at x≈0.3, aiming for a hover of at least 0.15 there and then easing off closer to the center.

Checking the x=0.1 to 0.4 points now: the sum P+Q comes out about -1.37 at x=0.1, -1.20 at x=0.2, and -0.95 at x=0.3, so the hover target grows steeply enough to keep the lander up near the pad edges.

Working through the hover target with a steeper gain of 3 and offset 0.3, I'm checking how the target grows as |x| increases toward the pad edge. Halving it to 0.5 times the delta gives a hover height near 0.02 at x=0.2 and about 0.14 at x=0.3, so the lander should stay airborne outside the pad.

I'm checking the steeper hover target: with a gain of 0.5 and the |x|-dependent term, the hover height comes out near 0.02 at x=0.2, 0.14 at x=0.3, and 0.28 at x=0.4, so the lander should only touch down when it's inside the pad. The slope is steep but the vertical response should keep up with it.

Now I'm settling on a gain of 0.25 for the V2 compression, which keeps the tanh squashing near 4% at x=0, so the hover logit becomes roughly V2 plus a constant offset.

Checking the x=0.2 case now: the hover target comes out near 0.1, so the lander should still touch down there, and I'm about to test x=0.3.

Now I'm checking the hover target at x=0.3, 0.4, and 0.5, which comes out to about 0.12, 0.25, and 0.36 above the pad.

Now I'm working out the landed-state override for the hover logit, estimating the small V3 term near the pad.

Now I'm checking the landed-state term for the hover logit: at x=0.25 the total comes out negative, and at x=0.3 it stays negative too, so the lander should stay airborne outside the pad.

Setting the landed-state cushion at M_2 = 2.0, I'm checking that a touchdown speed around 0.75 m/s stays below the point where the cushion would start firing.

Now I'm checking the lander's resting height to see whether the y term adds a meaningful offset to the hover logit at touchdown.

Now I'm working out which way the left leg swings, since its angle limits and motor speed seem to push it toward the lower bound.

Now I'm working out the leg geometry at rest: the leg angles settle at about ±0.4 under the motor speeds and limits, and that puts each leg's centre roughly 0.85 to the side and 0.29 above the lander's centre.

Working out the leg geometry at rest, the leg centres sit about 0.29 below the lander's centre and 0.85 to the side, so the legs' lowest points are roughly 0.565 below centre. That leaves the lander's resting height about 0.565 above the ground, which I'll use to estimate y_obs.

Now I'm checking what the ground force does to the legs: with the joint limits acting as hard stops, the contact pushes the legs up and outward, which would tend to rotate the joint toward a larger angle.

Working out how the legs behave on impact: the motor's 40 torque holds each leg at its 0.4 limit under the lander's weight, but a hard landing pushes them past that and they fold up, soaking up the energy before the motor drives them back out.

Checking what folding the legs fully to 0.9 would do: the leg bottoms rise to about 0.07 below centre, so the body would strike the ground.

Checking the leg's motor pushback: a folded leg returns toward its 0.4 limit at 0.3 rad/s, so each landing's energy gets soaked up and released over time.

Now I'm checking the leg's motor pushback once more: the fold-back is slow enough that the lander isn't flung back into the air, so I'll treat the landing as fine. The cushion term stays well below its threshold at the expected touchdown speed, so it doesn't change the result. Next I'm turning to the angle override on contact, bounding the combined V0 and V1 contribution to the logit.

Now I'm checking the angle override on contact: the V0 and V1 terms together stay bounded, so a cap of about 15 should cover the realistic range, though I'm considering a larger value for safety.

I'm settling the side-engine logit on contact at M = 25, since the bounded angle terms can reach about 21 in extreme cases. That leaves the side engines well negative, so logit0 wins unless the other logits say otherwise. I'm also weighing whether to cut the side engines entirely on touchdown, since a tilted lander with one leg in the air could still tip onto its body, but I'll go with the heuristic. Next I'm checking the vertical braking term at y = 1.4, where it comes out to essentially zero.

Checking the braking terms now: the saturation on the vertical and velocity terms only shifts the effective height and speed by a few percent, so the braking still kicks in well before the lander reaches the ground.

Now I'm re-checking the braking at the crossing: the hover target comes out near zero at y≈1.0 and only grows as the fall continues, so the angle controller shouldn't block the main engine unless the lander is tumbling. Then I'll look at the initial state, where it's already falling at about 0.53 from 1.4.

I'm checking the initial upward impulse case: a vertical velocity of +0.5 would carry the lander up to about y=1.5, still inside the viewport, so the episode wouldn't end there. Next I'm making sure the angle control stays stable under soft saturation, and then I'll turn to the x-position control.

Now I'm checking the angle target from the x-position term, where the clipped control signal shrinks the result by only about 3% at the extremes. Then I'm comparing the hover and angle logits directly: the hover logit wins only when its term is larger than the absolute value of the angle term and also beats the zero logit.

Checking the remaining logit comparisons: the side engines stay negative, and the hover logit only wins when it beats both the angle logits and zero. Next I'm confirming that the unused hidden units output exactly zero, and I'll pin down the remaining weight entries for the vertical terms.

Now I'm filling in the weight matrix W2 for the designated units: a 0.3 at index 0, 0.3 at index 1, 0.25 at index 2, and the remaining entries in those rows left at zero.

Setting the first-layer weights next: the x row gets 1.25, 1.5 and -1.5 in its designated columns, the y row gets 0.25, and the vx and vy rows get their own entries. The theta and omega rows feed the angle terms with negative coefficients.

Still setting the first-layer weights for the pair of leg contacts and checking the sign on the x-terms...

Still filling in the output weight matrix, listing the rows for each logit...

Still working out the output weights: the matrix needs the big coefficient on the side-engine logit and the ±6.67 terms for the angle contributions, and I'm converting the hover term to the same scale.

Now I'm fixing the constant terms in the output layer, working the hover logit's offset so it comes out to zero at the origin, and checking the state at t=0.

Now I'm working out the first-layer activations at this state, where the lateral term and the velocity term together push the angle target up to about 0.4, and I'm estimating the resulting angle logit.

Now I'm checking the vertical terms at the starting state: the lander's height gives a small negative contribution that gets cancelled by the constant offset, so the hover logit comes out to zero, and the vertical velocity term pushes the hover logit up by about 2.6.

Checking the trajectory now: the lander starts at y≈1.4 with vx≈0.58, so if it free-falls it reaches the braking threshold near y≈1.0 after roughly 21 frames, and I need to see whether that lateral drift still leaves it over the pad.

Now I'm checking the braking phase: the lander keeps tilting during the fall, so the main engine's sideways component cancels most of the lateral speed before touchdown.

Now I'm checking the angle term near the end of this stretch, where the lander is around y≈0.55 and still braking toward the hover height, so the lateral correction should bring x back toward zero. Then I'll look at how the dispersion torque and the angular-velocity term interact with the main engine's firing.

I'm checking the leg-contact unit and the side-engine gains, where the bang-bang rule matches the heuristic. One concern is that the hover condition can override the main engine when the angle term is large, as it might be during the initial fall.

I'm checking whether the braking can start early enough: if H only grows past the angle term after about ten frames, the lander keeps falling for roughly 0.2 seconds at high speed, which could leave too little room to stop before the ground.

Working out whether the angle controller's firing can be delayed long enough to crash: if the main engine is held off for about ten frames while the lander falls past the braking threshold, the stopping distance ends up larger than the remaining height. The catch is that the angle error should settle during the fall, so the angle term A drops back toward the deadband and the hover logit can take over.

Checking whether the angle error settles before the braking threshold: at frame 21 the angle is only about 0.15 with an angular velocity near 0.15, so the angle term may still sit around 0.05 to 0.15 at the moment braking should begin.

Checking the braking threshold with a stronger velocity gain: if the vy coefficient goes from 0.5 to 0.6, the firing condition tightens, so the lander starts braking a little earlier and the stopping margin grows.

Working through the braking threshold with a steeper velocity gain: the lander would start braking a little later from a higher point, and after a short delay it would still have about half a meter of room before touching down.

Now I'm weighing a vertical gain of 0.6 instead of 0.5, since a stronger velocity term should start braking a little earlier and leave more margin before touchdown. I'm checking whether that could destabilize the bang-bang firing, and it looks like it only damps the descent, so I'll keep it. I'm also considering whether to shrink the height gain, but I'll leave it as is for now, and then look at how the hover gating interacts with the angle term.

I'm weighing whether to scale the side-engine logits down so the main engine takes priority when braking is needed, since the current gating could delay the burn too long. The worry is that if the main engine always wins, the angle might drift unchecked, so I'm checking whether the side engines still get enough authority when the angle error is large.

I'm weighing a larger angle coefficient of 6 instead of 1, so the main engine wins more often during braking, and accepting that the side engines will step in to correct the angle when it grows large.

Now I'm settling the side-engine gain at 6 instead of 10, so the main engine wins more often during braking. The side engines still take over when the angle error grows, and the leg override stays at 25.

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Now I'm checking the landing itself: once both legs touch and the engines go quiet, the lander should settle, though the pad's low friction could still let it slide if there's leftover lateral speed.

Now I'm checking the friction and sleep behavior after touchdown: at 0.1 friction, a touchdown speed of 0.5 m/s only slides about a tenth of a unit, which is fine, and the approach controller keeps the lateral speed small near the pad.

I'm checking whether the lander can land safely at the edges of the pad, where the hover height drops near the ground; if it reaches the ground off-pad and the engines cut, that would be a failure.

Now I'm weighing a wider hover margin near the pad edges, scaling the hover target up so the lander stays clear of the ground when it drifts off-pad.

I'm checking whether a hover target that is 0.7 times the horizontal offset would make the lander stay clear of the ground near the pad edges. At x=0.15 the target drops to roughly zero, so it only lands when it's close to the pad. I'm also weighing whether that steeper gradient could cause trouble as the lander moves toward the center.

I'm checking whether the lander still reaches the ground near the pad at the steeper hover gain, and it should, since the target drops roughly as fast as the lander's descent at that point. The velocity damping keeps the horizontal speed shrinking toward the center, so the lander follows the target profile down and touches the pad.

Now I'm working out the hover target with a gain of 0.7 instead of 0.5, so the constant term and the bias in the last row shift to match.

Checking the hover target at a few horizontal offsets: at x=0.15 it drops to about zero so the lander lands, while at x=0.25 to 0.5 it rises to roughly 0.13 to 0.65, keeping it clear of the pad edges.

Checking the hover target at this height: it keeps rising with horizontal distance, reaching about 0.55 at x=0.5 and roughly 0.85 to 0.94 further out, so the lander starts high and descends toward it. I'm fairly comfortable with the tanh-based values I computed, since they already account for the saturation.

I'm double-checking the hover law: the engine fires when 10H minus 0.5 exceeds the other candidates, with H including the velocity term, so at equilibrium the lander should hover a bit below the target. I'm also expecting the bang-bang firing to toggle roughly each frame, with vertical velocity oscillating only slightly. Finally, I'm estimating the episode length at a few hundred steps and checking whether the braking phase early on can cancel the initial lateral drift before it reaches the viewport edge.

I'm checking the lateral drift during the free fall: the angle target sits near 0.39, so the braking thrust is a little weaker, but the higher vertical gain should still keep things on track.

Now I'm laying out the weight matrices row by row for the network, starting with the first layer and then the biases.

Zeroing the second-layer biases and the non-designated weights makes those hidden units output exactly zero, so their output-layer rows don't matter. That means only rows 0 through 5 of the third-layer weights and its bias need rewriting.

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Checking whether a 3.0 cushion gain would stop the lander from re-firing when it touches down off-pad, since at x=0.4 the current gain pushes the hover term slightly positive.

Checking whether the lander could recover if it touches down off-pad at around x=0.4: the main engine would lift it, and once it's airborne the hover target would guide it back toward the pad.

Still checking the hover target near the pad, and whether the heuristic reproduces the trace at t=80.

Checking the main-engine logic at t=80: the hover target comes out around 0.255, and the heuristic gives a value that points toward firing the engine.

Checking the neural network's output at this point: the first-layer value gives about 0.34 and the third-layer value about -0.94, and the second layer comes out near -3.05, which means the main engine stays off and the action is 1, matching the recorded trace.

Checking the tanh value for 0.489 by hand, it comes out to about 0.453, which matches. Next I want to confirm the lander still settles near x=0 instead of oscillating sideways once the lateral offset is under 0.2.

Checking whether the heuristic's side-engine deadband still holds with the lower angle gain, and it does, since the firing threshold is the same at A > 0.05. Next I'm looking at whether the controller stays stable during touchdown, when the main engine could starve at low altitude as the lander keeps accelerating downward.

Writing the weight matrix rows...

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Still writing the weight matrix rows...

Still writing the weight matrix rows...

