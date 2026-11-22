The network isn't descending; it hovers between about y=0.78 and 1.4 across all 1000 steps, never getting near the ground. It fires the main engine almost constantly, so it seems to have learned to hold altitude rather than land. The x drift is visible, but the descent is so slow that it barely registers over the run.

So the policy keeps the main engine firing almost constantly, which cancels gravity and stops any real descent. I'm now considering replacing the learned behavior with a simpler controller: side thrusters driven by angle and angular velocity, and the main engine throttled by vertical speed and height, with x drift addressed only as far as the fixed architecture allows.

I'm weighing a different approach: picking four hidden units to encode specific signals, like falling speed, tilt, angular velocity, and horizontal drift, and wiring them into the output logits. Since the other hidden units already feed the outputs with small weights, overwriting all of them would be costly, so I'm considering zeroing the network and building a minimal controller from scratch instead.

I'm still weighing whether to overwrite the output weights so only a few new hidden units drive the logits. Zeroing every row of W3 would mean thousands of edits, so I'm looking at adjusting the biases and the key paths instead, hoping the new features dominate the small existing contributions.

I'm estimating the typical size of the logits: W3 entries run around 0.1 to 0.4, and summing 64 hidden contributions gives a spread of about 1.6. So I'd need the chosen units to push each logit well past that, meaning weights of roughly 5 to 10 and input weights large enough to saturate the tanh.

I'm working out how to route the control logic through both hidden layers, since the fixed 8→64→64→4 architecture means the signal has to pass through each of them. Repurposing the last few units in the first layer looks workable, but the second layer mixes all of the first layer's outputs, so changing those units would also shift what the second layer computes.

I'm sketching a hand-built controller for the two hidden layers: four units in the first layer would encode altitude, angle, and horizontal signals, with the tilt target set by horizontal position and velocity.

Now I'm recalling a standard lunar lander heuristic: target an angle that points toward the center, clipped to about ±0.4 radians, and a hover height tied to horizontal offset, then driving the angle and vertical speed toward those targets with damping, and overriding to just damp the fall once a leg touches down.

I'm settling on a simpler fix: make the policy descend from high altitude by only firing the main engine when falling too fast or near the ground, and use the side engines to keep the lander upright and nudge it toward the center.

I'm thinking about whether the network can be steered with a few strong hidden units, since rewriting every output weight would take too many edits. The simplest version is a bang-bang controller that fires the main engine only when falling too fast or near the ground, which is roughly how the standard LunarLander heuristic chooses actions.

Still writing the heuristic...

Still writing the heuristic...

Still writing the heuristic...

Still writing the heuristic...

Still working out how to approximate the heuristic's clipping with tanh, since a saturating function only gets close to ±0.4 and doesn't match it exactly for small inputs.

I'm dropping the clipping on the angle target, since it only matters when the commanded angle gets large, which should be rare in practice. A plain linear combination of x and vx will do as an approximation. The remaining difficulty is that the final choice depends on comparisons, which a linear map can't express directly.

I'm working out how to turn the heuristic's branch logic into logits, so the left, main, and right outputs each track their own comparison and the argmax picks the matching action.

Still working out the logits: a baseline for doing nothing, then a side-engine term tied to the angle target, and a main-engine term that compares hover demand against the tilt.

Still working out the logits for the main engine, trying to combine the hover demand and the tilt into one score that only goes positive when hovering clearly wins.

Still working out the logit for firing the main engine, combining the hover demand against the tilt with a threshold offset.

Still working out the logit for the main engine, and how to approximate the absolute value of the angle term with ramp-like units through tanh.

Still working out how to approximate the absolute value with tanh units. Since they saturate, they can't give a true linear ramp, but near the decision boundary the bounded version should still get the sign of each comparison right, and far out the chosen action stays the same.

I'm dropping the abs term from the main-engine logit and firing it on hover demand alone, since many simple lunar lander controllers work that way. Next I need to sort out the sign convention for the angle target.

Still writing the heuristic...

Still writing the heuristic...

Still writing the heuristic...

Still working out how to approximate the clipping of the angle target with tanh, scaling the gain so the slope at zero matches the identity.

I'm working out how to get the magnitude of x0 for the hover target, since a single tanh unit only captures its sign and the hover height needs the actual distance from center.

I'm dropping the dependence of the hover target on horizontal distance and just setting it to zero, since the lander starts near center and the drift shouldn't be large. That leaves the hover demand as a simple function of altitude and vertical speed.

Simplifying the hover target to a linear combination of y and vy, so the main-engine term needs no abs or multiplication. The angle target stays as a soft-clipped tanh of the horizontal signals, and I'm adding a touchdown override that zeroes the angle command and just damps vertical speed once a leg is down.

Still working out the leg-contact override: once a leg touches down, I want to zero the angle command and just damp the vertical speed so the lander can settle and go to sleep.

Still working out the leg-contact signal, approximating an OR of the two leg flags with a saturating tanh over their sum so it switches on as soon as either leg touches down.

Still working out how to combine the contact gating with the angle and hover terms, since multiplying the two together isn't something a single affine-plus-tanh layer can express directly.

I'm dropping the leg-contact override, since multiplying the contact signal by the angle and hover terms isn't something this layer can express. I'll rely on ground friction and the leg springs to settle the lander after touchdown, though I'm worried that side-thruster corrections could tip it if one leg lands while it's still tilted.

I'm considering a fallback where the controller simply picks "do nothing" once the error is near zero, so the lander stops getting pushed and the physics engine can put it to sleep.

I'm checking whether the controller stays quiet once the lander is at rest: if the hover and angle targets both come out near zero, the fire logits should drop below threshold and the policy picks do-nothing, letting the body fall asleep. I'm now computing the hover term at rest, where y should sit near zero if the lander touches down at pad height.

Checking the resting case: with the lander on the pad, the hover target comes out near zero, below the firing threshold, so the main engine stays off. The angle target is only a small fraction of x, so the correction stays tiny and the side thrusters shouldn't fire either.

Still working out the hidden-layer weights, starting with the first tanh unit for the angle term.

Still working out the second hidden unit, where the angle target is built from a tanh of the horizontal signals with a scaling factor folded into the next layer, and I'm planning to use the raw angle and angular velocity directly in the angle-correction term.

Still working out how to pass the angle and hover terms through two tanh layers without distorting them, or whether the linear region of tanh can carry them.

Laying out the hidden layers: the first keeps raw inputs near-linear with small gains, while one unit saturates on the angle target. The second layer then carries the combined angle and hover signals forward in the linear range, and the output layer scales them into decisive logits.

Still working out the first hidden layer, starting with a unit that passes the raw angle through almost linearly, since the angles stay small enough that tanh barely bends them.

Still setting the input weights for the first hidden layer, one unit at a time, since each weight is a specific entry in the matrix.

Still setting the input weights for the first hidden layer, one unit at a time, so each pass-through unit sees only the signal it should carry.

Still setting the input weights for the first hidden layer, this time the pass-through units for the raw angle, angular velocity, height, and vertical speed.

Still setting the first hidden layer's weights, this time the unit that tracks the clipped angle target through a scaled tanh of the horizontal signals, and I'm zeroing out the other inputs so it doesn't pick up noise.

Now I'm checking the ranges: the angle and angular velocity stay small enough that tanh barely bends them, while y runs up to about 1.4, where tanh compresses it a bit, though that's fine since a high lander just needs a strongly negative hover demand.

I'm checking the sign of the hover term: with the target at ground level, a large positive y makes the hover demand strongly negative, so the main engine stays off and the lander falls. Near the ground with a strongly negative vertical speed, the demand should flip positive to fire the engine and slow the descent.

I'm noticing that the hover term is built from the absolute height, not the distance above the pad, so at y around 1.4 it comes out strongly negative and the main engine stays off regardless of vertical speed. That only changes once the lander is close to the ground and falling fast enough to push the term positive.

Working through whether the heuristic's free-fall-then-brake pattern holds up: with no thrust, downward speed builds as y drops, so near the ground the hover term should flip positive and fire the main engine to cushion the landing. I'm leaning toward trusting the official heuristic here, since it's been validated in the environment.

I'm realizing the hover target should scale with horizontal distance from the pad, since dropping it would make the lander descend before it has centered itself. So I need a way to get the absolute value of the horizontal offset out of the network, and I'm thinking about using two hidden units to do it.

Still weighing whether a single-unit approximation of |x| is possible, since tanh alone can't give the magnitude cleanly and multiplying units together isn't an option.

I'm trying to get an absolute value of the horizontal offset out of tanh units, since the hover target should scale with distance from the pad. A plain even function won't come from a symmetric tanh pair, and the product |x| = x·sign(x) can't be formed in a single affine layer. So I'm looking at a folded tanh arrangement that could approximate the magnitude.

I'm weighing whether the hover target can drop the |x| term and still keep the lander centered over the pad, since an exact absolute value is hard to get from tanh units alone. Approximating |x| by summing shifted ramps runs into the same problem, because tanh can't produce a clean ReLU-like shape without a product. So I'm considering whether some other mechanism could steer horizontal navigation instead.

I'm still leaning on the horizontal tilt: the angle target depends on x and vx, so the lander can steer toward center while gravity handles the slow descent. Near the ground the falling speed should flip the hover term positive and brake the fall.

I'm checking whether dropping the horizontal-distance term from the hover target is safe: the tilt-based correction still works independently of altitude, and the thousand-step budget leaves room to center the lander before touchdown, as long as the side thrusters respond properly.

I'm going to leave the absolute-value term out of the hover target and set it to zero, since building |x| from tanh units alone is too awkward right now. Horizontal correction should still come from the tilt target, which depends on x and vx and works regardless of altitude. I'm keeping the altitude braking as it is, though I'm aware the x-drift in the earlier failing run was large, so this simplification is a real risk.

I'm settling on hover_targ = 0 and dropping the |x| term, and I'm also considering dropping the clipping on the angle target, since the horizontal values are small enough that the raw combination of x and vx should stay in a reasonable range.

Clipping the tilt target to ±0.4 still seems worth keeping for stability, and it only needs one tanh unit with a constant 0.4 scale on the output, so no multiplication is involved. Next I'll work out the forward pass through the second hidden layer and the output.

Now I'm setting up the next layer: the angle-to-target term is the clipped tanh unit scaled by 0.4, and I want the half-weighted error combined with the current angle and angular velocity.

Working out the hover term's linear approximation now: for small values, the tanh units pass the angle and angular velocity through almost unchanged, so the angle demand becomes a simple weighted combination of the tilt target and those two states. I'm also writing the hover demand in terms of the horizontal offset and its velocity.

Checking how the hover approximation holds up: the tanh of y compresses large heights, so for y near 1.4 the pass-through assumption loses about a third of its magnitude. That matters early in the episode, when the lander starts high.

Checking the starting height: the lander begins near y≈1.4 in normalized units, where tanh compresses the value to about 0.885, so the hover term comes out less negative than it should. That means the controller will read the lander as lower than it really is and might fire the main engine a bit earlier, though the direction of the correction stays right.

I'm setting up the second hidden layer now, so that the hover and angle demands pass through as near-linear combinations of the first-layer units, with the sums kept small enough that tanh stays in its linear range.

I'm checking how tanh compresses the second-layer inputs: the combined angle and hover terms could reach about 1.7 in magnitude, which saturates somewhat, though near zero tanh stays close to linear and that's where the decision threshold sits.

Setting up the second hidden layer's first unit now, which combines the first-layer angle, angular velocity, and clipped tilt target with weights of -0.5, -1.0, and 0.2 to approximate the angle demand.

Setting the first-layer weights aside for now, I'm working out the second hidden layer: one unit that takes the angle, angular velocity, and clipped tilt term to approximate the angle demand, and one that takes the two height-related terms to approximate the hover demand. Then I'll zero out the contributions from the older hidden units so the new logic drives the output.

Zeroing every row of the output weight matrix except the two new units looks like the only way to keep the other 62 hidden units from adding noise to the logits.

Zeroing out the rows of the output weights for the 62 unused hidden units, then writing in the custom values for the two kept rows and the bias vector.

I'm settling on zeroing the output rows for the other 62 hidden units, so their arbitrary values can't leak into the logits. Only the two repurposed units will contribute, which means the later h2 units are safe to leave with their original weights.

I'm checking whether the untouched first-layer units, 5 through 63, still leak into the two custom second-layer units through their original weights, since I only rewrote the rows for units 0 through 4.

Zeroing the column-0 and column-1 entries of W2 for the untouched first-layer units 5 through 63 is needed, since their original dense weights would otherwise leak noise into the two custom second-layer units.

Still weighing whether the other hidden units' column-0 and column-1 weights from units 5 through 63 need zeroing too, since they'd otherwise leak into the two custom second-layer units.

I'm going to zero out the column-0 and column-1 entries of W2 for the untouched first-layer units 5 through 63, since otherwise their original weights would leak into the two custom second-layer units. Writing each of those entries individually is tedious, but it's safer than retyping full rows and risking copy errors.

Rather than zeroing contributions from the other units, I could try making my custom units dominate with larger weights on the intended inputs. But the leftover W2 entries from units 5 through 63 are not small: their random sum could be around 1.5, comparable to my designed signal, so they'd still disturb the control. Zeroing those 118 entries is the more reliable fix despite the tedium.

Still zeroing out the W2 entries for the unused hidden units 5 through 63 in columns 0 and 1, since their leftover weights would otherwise feed into the two custom second-layer outputs.

I'm weighing whether to zero the W2 entries for units 5 through 63 one by one or to rewrite whole rows with the "W2 row i" format, since zeroing only the first two columns means copying 64 values per row without error. Either way, the edits to rows 0 through 4 need to be explicit in both columns so nothing relies on leftover defaults.

Rather than zeroing the leftover weights column by column, I could make the intended units dominate by scaling their weights up to around ten times the typical noise from the other hidden units. That would avoid retyping 59 full rows of the original matrix.

I'm weighing a different route: rather than reusing existing hidden units and cleaning up their leftover weights, I'd dedicate a fresh unused first-layer unit to each needed signal and only connect those into the second layer.

I'm considering whether to stop relying on the shared hidden units entirely and instead drive the final decision from large gains in the custom path, so that the signal outweighs the summed noise from the other 59 units.

I'm settling on a bang-bang design: with a gain of about 50 inside tanh, the two second-layer units will sit near ±1 and effectively encode only the sign of the angle and hover demands. Noise from the other units should rarely flip that sign, so I'll define the raw angle demand as before and feed it through that high-gain path.

I'm weighing a high-gain design where the second-layer units saturate near ±1 and effectively encode only the sign of the angle and hover demands. With a large gain, my intended term should dominate the summed noise from the other hidden units, though I'm still checking how big that leftover contribution could get.

I'm checking how large the leftover noise from the other hidden units could get compared with the intended signal. Near the decision threshold the two are roughly comparable, so a high gain only reliably settles the sign when the signal is well away from zero.

I'm weighing a high gain of about 50 on the raw path, so the hidden pre-activation gets pushed far into saturation and the units behave almost like sign detectors. The only uncertain region is right near zero, where the raw combination is within roughly 0.02 of the threshold.

Noise from the untouched units still gets summed into the same pre-activation, and that part doesn't scale with my gain, so it stays around 2.3 regardless of how large I make the intended terms.

I'm realizing the large gains on my edited W2 entries should swamp the roughly 2.3 noise from the other hidden units, so I can skip zeroing those 118 entries. Now I'm checking whether the same interference problem shows up in the output layer, where the logits sum over all 64 second-layer units.

I'm checking whether the other 62 second-layer units still matter at the output: with small original W3 weights their summed contribution is only around 1.6 per logit, so large weights on my two units should dominate. That means I can leave the rest of the matrix untouched.

Now I'm checking the first-layer units I plan to reuse: the ones I'm editing need all eight of their input weights set explicitly, which should keep the hidden layer free of leftover values from the original matrix.

I'm settling the first layer: five hidden units (0 through 4) get all eight input weights set explicitly, so no leftover values from the original matrix leak in. The remaining noise can only come in at the second and output layers, and I plan to overpower it with large gains on my own path.

Still setting up the first-layer units: I'm fixing the weights for the pass-through units and the clipped angle-target unit, and I'm considering adding a sixth unit for x.

Next I'm setting up the second layer: one unit for the angle correction, built from the hidden-unit outputs for angle and angular velocity plus the clipped target term, and one unit for the hover signal.

I'm converting the angle target into a form I can wire into the second layer: it's 0.4 times the tanh output of the fourth hidden unit, which already carries the scaled clipped combination of x and x-velocity. I still need to decide how that term combines with the angle and angular-velocity signals.

I'm setting the angle target to be 0.2 times the fourth hidden unit, minus half the angle and the angular velocity, and I'm now scaling the whole angle term by a large gain around a small threshold so it acts almost like a sign detector.

I'm weighing how smooth the gain should be: a moderate gain keeps the response near-linear for small errors and saturated for large ones, though the actions are discrete on/off anyway, so some chatter near the threshold is expected and matches the original heuristic.

I'm setting the angle-control unit's weights: the clipped angle target enters with a gain of 3, the angle with -7.5, and the angular velocity with -15, plus a bias of -0.75 to shift the threshold.

I'm settling the second-layer hover unit next, with the same high-gain approach so its sign is set by the hover demand rather than the leftover noise from the untouched weights.

I'm settling the hover signal now: it's -0.5 times the altitude and -0.5 times the vertical velocity, and I'm planning to make it the main-engine trigger whenever it's positive and above the small threshold. Since only one engine fires per step, the final choice among the actions can be left to comparing their relative strengths.

I'm setting the hover branch as its own logit, scaled by a gain G2 on hover_todo minus the threshold, without subtracting the angle error, so the main engine can win when the vertical demand clearly dominates. The side-thruster logits use the angle error with opposite signs, and the zero baseline for doing nothing means that if everything comes out negative, no engine fires.

Setting up the second-layer hover unit now: its pre-activation is the hover demand scaled by the same large gain, minus the threshold, which comes to -7.5 on each of the two vertical inputs and a bias of -0.75. The first weight in that unit, W2[2,1], is being set to -7.5.

I'm settling the output logits now: the side-thruster logit for firing left should rise with the angle signal, while the one for firing right should pick up the opposite sign.

I need a symmetric detector for the negative angle threshold, since the current unit only separates angle_todo at +0.05 and can't tell slightly negative from strongly negative. So I'm adding a second angle unit with its own gain and threshold at -0.05 to drive the fire-right decision.

I'm restructuring the second layer into three detectors: one for angle above +0.05 (fire left), one for angle below -0.05 (fire right), and one for hover demand above +0.05 (fire main engine), with the third unit taking the spare slot among the 64.

Setting up the angle-left detector now: it takes 15 times the angle, with weights of 3 on one hidden unit, -7.5 and -15 on two others, and a bias of -0.75. For the angle-right detector I'm flipping the sign of the angle term, so it fires when the angle drops below the negative threshold.

I'm setting up the hover detector for the second layer: its weights on the two vertical inputs are -7.5 each, with a bias of -0.75. Now I'm turning to the output logits, keeping the do-nothing baseline at zero.

Setting the output-layer weights for the do-nothing column to zero so they add nothing directly. For the fire-left column, I'm putting a strong weight of 20 on the angle-left detector and zeroing the other two detectors' contributions there.

Setting the output weights for the hover-main logit so it gets a strong positive push from the hover detector, and zeroing its other contributions. The fire-right logit gets the same treatment from the right-angle detector, with no bias shift.

I'm checking whether the noise from the other hidden units could outweigh the signal: the angle detector's coefficients are 3, 7.5 and 15, and with typical angles and angular velocities that are small, the main uncertainty is how much the fourth hidden unit contributes.

I'm checking whether the unit's input noise can overwhelm the signal: the fourth hidden unit can push the angle term to about ±3, which is a few times the noise spread of roughly 2.3. That leaves a reasonable margin, though borderline cases could still flip.

I'm raising both gains to 30 so the detectors saturate harder against the noise from the other hidden units, which roughly doubles the signal margin. That means recalculating the weights and biases for the angle-left, angle-right, and hover units, and considering a slightly larger output gain as well.

I'm settling on gains of 30 for the angle and hover detectors and a weight of 25 on the output logits, since the signal needs to dominate the noise from the other hidden units. The tanh saturation means those hidden values will sit close to ±1, which is what I want. I still need to confirm the sign convention, so that the fire-right branch matches the heuristic's angle_todo < -0.05 case.

I'm checking that the hover rule and the angle rules match the original heuristic's priority, and I'm dropping the comparison against the absolute angle for now, which should be acceptable.

I'm checking that the priority order is roughly preserved by the argmax selection, since the three conditions are mostly mutually exclusive anyway. Next I want to confirm that the tanh inputs stay in a usable range across the observed values of angle, angular velocity, height and vertical speed.

Checking the tanh compression on each input and finding that the do-nothing default holds at rest, since every detector sits near tanh(-1.5), about -0.9.

I'm checking the threshold math with a gain of 30: at zero input the detectors sit near tanh(-1.5), about -0.9, so the do-nothing logit wins. Once the input rises past 0.05, the detector flips positive and its logit overtakes the zero baseline, so the action fires.

I'm checking how the target angle scales at the extreme edge of the viewport, where the tanh term saturates near 1, so the angle target sits close to 0.4.

I'm checking that the compressed angle term lands at about 0.4 at saturation and has unit slope near zero, so it matches the unclipped behavior. Next I'm assembling the angle_todo formula with the u4 scaling.

Recomputing the coefficients with the gain raised to 30, the u4 term for the angle-left detector works out to 6.0 instead of the 3.0 I had before, so I need to redo the weights from that.

Now I'm writing out the second-layer weights for the angle-right detector, with gain 30 folded into each coefficient.

Still writing the hover and output weights...

Still writing the output-layer weights...

Checking the output-layer weights now: the off-state of each detector pushes its logit strongly negative, so the do-nothing option wins at rest. The on-state gives a large positive contribution that rises smoothly past the threshold. I'm also confirming that the unit indices I picked don't conflict with anything, since I'm overwriting those weights completely anyway.

Checking the hover detector's sign at the start of an episode: with y around 1.4 and vy around -0.5, the two vertical terms partly cancel, and the result lands near -13.3, so that detector stays clearly off.

I'm checking the steady state after landing: with y and vy both near zero, the hover detector's input is about -1.5, so the fire-main logit stays off and the lander simply rests.

Still writing the first-layer weights for the angle pass-through unit...

Still filling in the first-layer weights for the pass-through units...

Still filling in the first-layer weights for the remaining pass-through units...

Still writing the first-layer weights, zeroing out the stray entries so the pass-through units stay clean.

Still writing the weights for the angle-left detector, setting its gains on the angle and angular velocity inputs.

Still working through the second-layer weights for the angle-right detector...

Still working through the second-layer weights, adding the cross-terms for the hover detector and checking how the leftover hidden-unit contributions could leak in.

Still working through the output-layer weights, zeroing the stray cross-connections so each action detector drives only its own logit.

Still zeroing the output-layer rows and overriding the biases, so the three action logits are driven only by their detectors.

Still zeroing the output biases and the stray output-layer rows, so the three action logits are driven only by their detectors with a near-zero baseline.

Now I'm checking the input scaling: the raw state values go straight into the network, which matches the formulas I've been using.

I'm confirming that the input indices line up with the state layout, with x at index 0 and the angle at index 4, and that unit 4 reads x and vx while units 0 and 1 read the angle and angular velocity. Those weight assignments check out, so I'm moving on to finalize the edit list.

Checking the pass-through units next: each one reads a single input, so the first-layer wiring is clean. I'm also keeping the gain at 30, since tanh is already close to saturation around that point and a higher gain would mostly make the threshold sharper and more sensitive to noise.

Still writing the first-layer weight edits for the input-to-unit wiring...

Still filling in the first-layer weights for the input-to-unit wiring...

Still writing the output-layer weights...

Still writing the output-layer weight edits, zeroing the leftover rows and biases so each action logit follows only its own detector.

Still checking the first-layer weight layout, confirming that each row indexes an input and each column a hidden unit.

Now I'm checking the input-to-hidden wiring for the angle, y, vy and angular velocity pass-through units, confirming each one reads only its intended input. Next I'm zeroing the remaining first-layer entries for hidden unit 0.

Checking the first-layer column for hidden unit 0: only the angle input feeds it, so the other seven entries are zeroed. I'm also zeroing the angle weight for hidden unit 4, leaving only x and vx feeding into it.

Still filling in the remaining weight entries for the output layer...

Still checking the sign of the coefficients on the angle-left detector: the u4 term is positive while the u0 and u1 terms are negative, which matches the intended behavior.

Checking the column-two coefficients now: the hover detector's gains come out to -15 on both hidden units two and three, matching what I wrote in the second-layer table.

Now I'm wrapping up the diagnosis: the lander keeps the main engine firing nearly all the time, so it hovers between roughly y=0.8 and 1.4 for the full episode and never lands, timing out at around -58 reward.

