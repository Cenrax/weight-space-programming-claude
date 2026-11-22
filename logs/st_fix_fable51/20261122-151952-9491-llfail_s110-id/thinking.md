I'm working out why this network fails before I try to hand-edit its weights into a working controller. The trace shows the lander hovering around y≈1.0–1.4 for 1000 steps without descending, drifting right to x=0.67 and back, with the main engine fired 584 times. My working theory is that the policy fires the main engine whenever vy is slightly negative, which holds the altitude near 1.0 and

Now I'm moving on to the heuristic itself, which sets a target angle from the horizontal and vertical offsets and a target hover height from the horizontal offset. I'm thinking about how to fold those into the hidden units of the network.

Still working through the heuristic's action selection: it picks the hover engine when the hover correction dominates, and otherwise fires one of the side engines depending on the sign of the angle correction. I'm now checking which direction the side engine pushes the lander at zero angle, to confirm that action 1 really produces a leftward force.

Now I'm checking the sign conventions for the side engines: firing action 1 at zero angle pushes the lander left and applies a positive torque, so it increases the angle, while action 3 does the reverse.

I'm asking whether the heuristic is really needed, or whether a simpler controller could work reliably. The plan is to build the logic from tanh units: one layer computes the features, a second combines them, and a third produces the action logits. The desired decision rules are a hover target based on horizontal offset and a clipped angle target, each with its own correction term.

Still working out the controller logic: I'm setting the logits so the hover action wins when its correction is largest, the side engines take over when the angle correction exceeds the threshold, and the main engine is otherwise idle, with logit0 held at the threshold.

I'm matching the heuristic's branch order to an argmax over four logits: a constant threshold for action 0, the angle correction for action 1, the hover correction for action 2, and its negative for action 3. With that setup the argmax reproduces the heuristic's choices, since ties only matter at exact equality.

I'm weighing whether tanh's roughly linear region can carry the hover and angle terms, and whether its saturation could do the angle clipping. Since argmax is unchanged by scaling, I can amplify in later layers.

I'm weighing how to approximate the heuristic's clip on the angle target, since tanh saturates smoothly and might stand in for it. For the absolute value of the horizontal offset, I'm looking at whether tanh units with offsets can approximate it, since a plain tanh of x only gives the sign.

I'm considering whether |x| could be built from tanh units using offsets, since a plain tanh of x only gives the sign. Another option is to skip the hover target's absolute value and reshape the terms in a later layer, using the first layer's tanh outputs for sign-like features.

I'm thinking about whether |x| can be built from tanh units with offsets, since a single tanh only gives a sign-like step. One option is a staircase: summing shifted tanh steps on both sides of zero to approximate the absolute value.

I'm testing whether a single pair of tanh units with an offset can reproduce |x|: the sum tanh(kx + c) + tanh(-kx + c) minus 2·tanh(c) is zero at the origin and levels off at a constant for large |x|, so the sign of the offset decides which way it bends.

I'm checking the numbers for the soft-abs pair at x=0.2 and x=0.4: the sum comes to about 0.22 and 0.75, so it's rising from zero and saturating as intended.

Checking the soft-abs pair at x=0.6 and x=1 gives about 1.19 and 1.49, against roughly 1.2 and 2.0 for a true 2|x|, so it tracks well up to about 0.6 before flattening. Scaling it by 0.275 gives the hover target. Still, each tanh only sees a linear input, so the next question is how the second layer can combine these terms without losing that shape.

I'm checking whether the hover target really needs the absolute value, or whether a simpler controller would be just as reliable. The heuristic usually lands near the center, so a faithful approximation with argmax over slightly imprecise features should be good enough.

I'm making sure the tanh-based controller still gets the lander to rest. Once it's on the legs, the heuristic zeroes the angle target and sets the hover target to a small damping term, so the lander can sleep, but the approximation has to keep that action at zero.

I'm now looking at how to force the leg-contact override through saturation: a tanh unit with a large negative term when the legs touch the ground, so that the angle correction is pushed to a constant while the hover term still passes through.

I'm using a leg-contact gate: one unit tanh(z + B·leg) and a second tanh(B·leg), subtracted, so the gated term passes through unchanged when the legs are off the ground and drops to zero once they touch. Since either leg can land first, the gating signal can simply sum both leg inputs.

Still working out the layer sizes and weight layout for the controller, counting how many numbers each layer needs.

I'm now settling the weight layout: the unused layer-1 units can be ignored as long as the used layer-2 rows are zeroed where they'd leak in, and I only need to fill in the few entries that matter.

Still working through the weight layout: the layer-2 columns pick up contributions from every layer-1 unit, so I'll zero out the unused ones, either by rewriting all 64 rows or by editing each entry individually.

Still laying out the layer-1 units: I want the angle target, clipped to ±0.4, to come from a tanh scaled by 0.4, and I'm weighing how to set the gain so it stays near linear for small inputs.

I'm settling on a soft clip for the angle target, using a tanh scaled by 0.4 with a gain of 2.5 on the horizontal-plus-velocity term so its slope at zero stays at one.

I'm settling the soft clip for the angle target: a tanh with gain 2.5 keeps the slope at zero near one, and I'm checking whether a gain of 3 would clip more sharply at the cost of some extra slope. I'll stick with the gain of 2.5 and write the angle target as 0.4 times that tanh, so the angle correction becomes 0.2 times the same tanh term minus half the angle minus the angular velocity. The hover target is next, scaled from the absolute horizontal offset.

Checking the two-tanh approximation of the hover offset at x=0.3, the sum comes out to about 0.47 against 0.6 for the true value, so it underestimates there, and I'm now testing x=0.1 to see how far off it is near zero.

I'm checking the sharper version of the hover approximation, with the inner tanh scaled by 4. At x=0.1 it gives about 0.10, and at x=0.2 about 0.38, close to the 0.4 I need. I'm now testing x=0.3, where the result starts to drop toward zero again.

Still checking the hover approximation: with the sharper gain the saturation at larger x costs some accuracy, but roughly 0.42 at x=1 against 0.55 is acceptable. I'm now writing the hover target as a scaled sum of those two tanh units plus a constant, and folding in the current height and vertical velocity terms.

I'm settling on the first layer-1 unit for the vertical terms, a tanh of y plus vy at a small gain so it stays close to linear across the range I care about. Near the ground it's accurate, and high up the error only shrinks the hover command, which doesn't change its sign.

I'm settling the layer-1 and layer-2 setup for the controller, with linear terms kept at a small gain so tanh stays near linear. I'm now checking how much tanh distortion the decision boundaries can tolerate, since the hover target and the angle target have to be compared against each other and against the threshold.

I'm checking that a shared gain c on both layer-2 units keeps the comparisons intact, since tanh is monotonic and odd, so the threshold at 0.05 maps to tanh(0.05c) and the output logits can be set to match. The leg-contact gating is still unresolved, though, since the A − C combination it relies on isn't settled yet.

I'm checking whether the leg-contact gate still works with the hover term: with the legs down, the gated unit should push the hover command toward the small damping value, and I'm about to confirm that the same saturation trick covers it too.

I'm checking how the terrain height off the pad affects the y term in the hover target, since the observed height could be noticeably non-zero when the legs touch uneven ground.

I'm checking what y reads at rest: the pad is only flat for x within about ±0.4, so if the lander sits there the observed height should come out close to zero and the hover term won't keep firing the engine.

I'm now weighing whether to gate the hover term the same way as the angle term, with a leg-dependent unit, or to keep everything in the linear regime with moderate gains and accept small shifts in the decision boundaries, which should be acceptable since the 0.05 thresholds are heuristic anyway.

I'm checking whether the y-term needs gating at all, since on the pad hover_targ can reach about 0.08 for x near 0.15, which puts the hover command close to the 0.05 threshold. I'm now working out what y reads at rest to see how close it really gets.

I'm trying to work out what y reads when the lander is at rest. The leg geometry depends on the leg angle, and the observed height should land close to zero, probably within a couple of hundredths, if the legs are on the flat pad.

Now I'm estimating where y reads when the lander rests on the legs, working through the leg geometry and the joint angle to see whether it lands close to zero.

I'm estimating where y reads at rest, with the legs angled outward and the lander sitting on them, and checking whether that observed height comes out close to zero.

I'm weighing whether the hover target itself needs leg gating, since near the pad its term sits close to the 0.05 threshold. I could gate it the same way as the angle term, or drop it and let the lander settle to zero height, though that would ignore the sideways drift from the initial velocity.

I'm settling on a gating setup where a leg-contact signal B = 8 saturates the gated units, so they drop out once the legs touch down. I'm now laying out the first-layer units with small gains to keep them in the near-linear range.

Now I'm settling the first-layer units, with one tanh on the angle target and two on the hover target, each kept at a small gain where it's meant to stay roughly linear.

I'm settling the next first-layer unit so it tracks the angle and angular velocity together, then a third unit for the height and vertical velocity terms, each kept near linear with small gains.

I'm splitting the y term into two layer-1 units so the leg-contact gating can switch off the height part separately from the vertical-velocity part. Then I'm working out whether gating the angle target in that same first layer keeps the rest of the controller linear.

I'm now gating the leg-dependent terms in the first layer: the angle target, the hover target, and the angle and height parts each get a saturating leg-contact term, so they switch off once the legs touch down. The hover constant still has to be cancelled when the legs are down, so I'm adding another gated unit to do that.

Checking the saturation error at x = -1: tanh(3) is about 0.995, so the leftover term is small enough to ignore in the layer-2 output.

I'm folding the gating into layer 1 so the second layer only has to form linear combinations, and I'm writing the angle target as a gated tanh term minus the leg-contact unit.

Now I'm rewriting the hover term in terms of the gated units: half the hover target minus the height and vertical-velocity parts, with the height part coming from the difference of the gated units and the vertical-velocity part from an ungated one.

Now I'm setting the layer-2 units with a gain of 10, so the threshold comes out to tanh(0.5), and I'm checking how the hover and angle decisions compare against the heuristic's threshold.

Working through the gating for the layer-1 units, I'm checking how the saturation constant B = 8 keeps the leftover error negligible, and then writing the layer-2 angle and hover terms as linear combinations of the gated units.

I'm reconsidering whether the layer-2 units need a different gain, but I think the threshold is fine as long as it's set consistently with the heuristic's 0.05 cutoff. I'm also recalling that the gymnasium heuristic reaches rewards around 200 or so on typical seeds, which is the benchmark I'm trying to match.

Now I'm weighing whether the heuristic's post-touchdown behavior, with angle set to zero and hover driven by the negative vertical velocity, is worth matching exactly or whether it leaves the lander vulnerable to bouncing.

I'm checking the gating for the leg-contact case: with two legs down, the saturated tanh terms cancel out, so the angle and hover contributions drop to roughly zero. After touchdown the heuristic just zeroes the angle and keeps hover tied to the vertical velocity, and I'm looking at whether a small residual vertical speed could still trip the engine.

Now I'm checking whether the landing position holds up. The pad is flat for |x| ≤ 0.4, but success needs |x| ≤ 0.2, and I expect the heuristic to settle within about ±0.1 since it steers x toward zero while descending.

I'm checking the heuristic's hover rule: it fires the engine only once the height falls below the target minus the vertical speed, so with a fast fall it waits until about y = 0.9. I'm also confirming the sign convention for the angle thresholds, where a positive angle target should map to action 1.

I'm checking the sign of the main engine impulse: with the tilt, the thrust points partly sideways, and I want to confirm that a positive angle target really corresponds to firing the engine in the direction that raises the angle.

I'm checking the side-engine torque sign for action 1, with direction set to -1 and the tip and side vectors at zero angle. Working through the x-impulse from the side engine at θ=0, it comes out positive, which I need to confirm against the expected torque direction.

I'm checking the torque sign for the side engine at zero angle: the x-impulse comes out to -0.24 and the moment arm gives a positive torque, so action 1 rotates the lander counterclockwise, matching the heuristic's rule for a positive angle target.

I'm checking the sign convention against the heuristic at t=50: the angle target clips to 0.4 and the resulting action 3 matches the heuristic, which is a coincidence worth noting. Next I'm setting the scaling for the first-layer inputs, keeping the angle-and-rate term small near zero so it stays in the linear range, and I'm looking at whether the height term saturates when y is large.

I'm settling on smaller input scales, around 0.1 instead of 0.25, and bumping the layer-2 gain to match. The leg-contact saturation term stays negligible either way, so the gating still works, and I'm weighing whether the soft-abs and angle-target units keep their intended nonlinearity at that scale.

Writing the gated unit formulas...

Now I'm simplifying the two angle and hover sums into weighted combinations of the gated units.

Now I'm setting the layer-2 gain to 10 and writing the angle and hover decisions as tanh of weighted sums of the gated units, with the saturated terms canceling out when both legs are down.

Checking the float32 precision of the gated terms: tanh(8) rounds to about 0.99999977, so the leftover from the subtraction of the saturated units needs to stay negligible.

Checking the logit for the hover decision when only one leg is touching, I'm working out how the vertical-velocity term flips its sign against the threshold.

Checking the hover and angle thresholds against the leg-contact gating, with the layer-1 saturation terms still canceling out.

Next I'm checking whether a softer gain of 3.5 on the angle-target unit tracks the heuristic better near the center, since it gives about 0.134 at x=0.1 and 0.312 at a target of 0.3.

I'm settling on a gain of 3 for the x-and-velocity term, which gives about 0.12 at x=0.1 and 0.29 at x=0.3, and I'll keep the remaining first-layer units at indices 0 through 7 for the next part.

Still setting the weights for layer 2, so I'll fill in the first two input columns for each of the 64 rows, with the rows past the first eight left at zero.

Still working out how to zero out the garbage layer-1 units, so the weight edits stay compact.

Now I'm laying out the first-layer weights: the eight designed rows plus the bias, with every unused unit set to zero so it outputs nothing downstream.

Still setting the first-layer weights for the hover and angle units, so I'll specify the coefficients for the next unit's input terms.

Still laying out the first-layer weights, setting the specific coefficients for the hover and angle units and zeroing out everything else.

Still filling in the first-layer weights, setting the input rows for x, y, velocities, angle and leg contacts.

Still setting the layer-2 weights for the two output units, with the remaining entries for unit 1 going in next.

Checking the hover-term scaling now: the half-weighted target and the vertical-speed term both come out to the expected coefficients once multiplied by the gain of 10.

Writing the output layer weights...

Now I'm checking the hover term at the starting state, where the leg-contact gating is off and the height and vertical speed set the hover decision.

Checking the hover term at the starting state: the height and vertical speed give a strongly negative hover decision, which pushes the hover unit to -1. The angle unit comes out near +1, so the logits favor action 1, which matches what the heuristic would do here.

Checking the landed state now, with all legs in contact and the angle and velocities at zero, so the gated units should saturate and the hover and angle decisions should settle toward the engine-off branch.

Checking the landed case with one leg down: the layer-1 saturation terms are near 1, so their contributions cancel and the gating stays negligible. A touchdown with vy around -0.3 and one leg in contact still fires the main engine to soften the landing, which is the heuristic's behavior. The last thing I'm looking at is the no-contact case with a large tilt.

Checking the saturation at float32 precision: the tanh terms differ by only about 1e-5 after scaling by 50, so the leftover stays negligible. I'm also considering the bouncing case with one leg in contact, where the gating zeroes the angle decision and leaves attitude uncontrolled.

Checking the soft-abs term at x=0 now: the two tanh terms cancel against the linear piece, so the designed first-layer unit contributes essentially nothing there.

I'm double-checking the hover and angle sums at zero, since the two tanh terms cancel exactly by construction. I'm also considering whether the heuristic's landing threshold needs adjusting, though I'll keep it at 0.05 for now.

Now I'm checking the edge case where the lander drifts past x≈0.6 and the terrain there might sit above the hover target, though the heuristic has the same exposure.

Now I'm writing up the diagnosis: the network behaves like a hover policy, firing the main engine about 584 times out of 1000 steps whenever vertical speed dips slightly negative, which keeps the lander near y≈1 instead of descending.

Now I'm looking at the first-layer weights for the vertical-velocity input, which have the largest magnitudes in the network. That makes many hidden units effectively vy detectors, and the ones feeding the main-engine output are the ones to check.

Now I'm checking which first-layer units carry the vertical-velocity signal into the main-engine output, and the mix of signs there isn't clean. The largest input weights sit on the vy row, and the output bias for the main engine is the biggest of the three, so the altitude-hold behavior likely comes from both together.

Writing the first-layer weight rows now, with the velocity-sensitive entries and zeros for the rest...

Still filling in the first-layer weight rows, so I'm specifying the eight designed rows and the biases.

Writing out the second-layer weight entries now...

Writing out the remaining weight rows and biases for the output layer...

Checking whether a gain of 5 instead of 10 gives enough separation between the hover and angle thresholds without the tie problem at saturation.

Checking the hover threshold near the pad: the hover target is the negative of a weighted mix of height and vertical speed, and it needs to stay above 0.05 for the hover unit to engage.

I'm now working out how the hidden units map the vertical speed into a touchdown decision, since the landing threshold depends on height and vertical speed together.

Now I'm writing out the first-layer weight rows, with the velocity-sensitive entries and zeros for the rest.

