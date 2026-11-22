I'm seeing that the lander never actually comes down: it hovers around y≈1.0–1.4 for the whole 1000 steps, with the main engine firing almost nonstop alongside the side thrusters, so it drifts sideways to about +0.6 and back without really losing altitude, as if it's just fighting gravity

I'm now settling on a different approach: rather than re-deriving a working policy by hand, I'd replace the network with a hand-crafted controller built into the weights, using the hidden layers to approximate a known heuristic landing law with saturating nonlinearities.

I'm now writing out the lander's heuristic controller: the target angle is clamped to ±0.4, the hover target scales with the horizontal offset, and the angle and hover corrections get compared to pick between firing the main engine and the side thrusters, with legs in contact zeroing the angle correction.

I'm now working through the heuristic's hover correction: the hover target minus the current height, damped by vertical velocity, and when a leg touches the ground I zero the angle term and keep only the damping. Then I'm mapping the resulting angle and hover errors onto the discrete actions, picking the main engine when hover is the bigger need and the side thrusters otherwise.

I'm now sketching how to lay out the eight inputs and the two tanh layers so that a few hidden units can carry the hover and angle comparisons, and planning to zero out every other connection so the output logits depend only on those units.

I'm now sketching how the first layer's units should approximate the target angle and hover values, leaning on tanh being close to linear for small inputs and saturating to clip the angle target at ±0.4.

I'm weighing whether tanh can approximate the clipped angle target, since saturation would clamp it to ±0.4 on its own. The catch is that this value then has to feed forward linearly into the angle correction, which a single hidden unit can't carry through, so I'm looking for a way to do the comparisons across two layers instead.

I'm now spelling out the raw inputs as named features and writing the target angle as a clipped combination of position and horizontal velocity, with the hover target proportional to the absolute horizontal offset.

I'm settling on the exact decision rule from the heuristic: pick the main engine when the hover correction beats the angle correction and clears a small threshold, otherwise fire a side thruster by the sign of the angle correction. I'll then lean on the two tanh layers to approximate those comparisons well enough to get the right action, without needing precise values.

I'm settling on a compact way to encode the four action scores in the second hidden layer, so the output argmax follows the heuristic's if-elif order without needing exact continuous values.

I'm settling on how to wire the second hidden layer so that each of the four action scores gets its own unit, with the output weights picking out the largest one and everything else left near zero.

I'm setting up the output weights so each of the four hidden units in the second layer drives one action logit, with the main-engine unit tied to hover need and the side-thruster units tied to the sign of the angle correction. The remaining weights stay at zero, so the argmax is determined only by those four units.

I'm now setting up the first hidden layer so that one unit tracks the hover correction and another tracks the angle correction, using small gains so tanh stays close to linear, and keeping a third unit for the leg-contact case.

I'm now trying to pin down the leg-contact term and then set up a second layer that compares the hover and angle errors, with a gain-scaled gap between them to stand in for the heuristic's abs-value check. I'm reconsidering whether that abs can be approximated cleanly, or whether separate conditions would be simpler to encode.

I'm now working out the logit version of the heuristic: the main-engine logit tracks the hover correction scaled by K and offset down, while the two side-thruster logits track the angle correction with opposite signs, and the fallback logit stays fixed at zero.

I'm realizing that a pure argmax can't fire the main engine and a side thruster together, so if both corrections matter at once, the controller will have to pick one and may neglect the other.

I'm now working out the concrete weights for the input-derived hover and angle terms, planning to compute them in the first hidden layer with small gains so tanh stays close to linear, and then have the second layer pass the four action scores through to the output.

I'm working out how to approximate the hover target from the absolute horizontal offset, since tanh can't produce an exact abs value, and I'm considering whether a plain linear stand-in would be good enough for landing.

I'm settling on a simpler controller: drop the exact absolute-value term and just keep the angle near zero, firing the main engine when the lander is falling too fast or is still high, and using side thrusters to nudge it back toward the center.

I'm settling on the angle target as a clipped function of position and horizontal velocity, since that's what the original heuristic uses, and I'll take its sign convention as correct: the right-side engine for a negative angle correction and the left for a positive one. Vertical control just fires the main engine when the descent is too fast.

I'm working out an approximation of the clipped angle target and the hover target with two tanh layers, since exact absolute values and conjunctions are hard to encode that way, and I'm aiming for a policy that still lands reasonably well.

I'm defining the angle target as a clipped function of the horizontal offset and velocity, and the angle error as that target minus the current angle, minus a damping term on angular velocity. For the hover error I'm using a scaled version of the altitude-and-vertical-speed gap, with the absolute horizontal offset standing in for the exact |x| term.

I'm working out how to approximate the absolute value of the horizontal offset with tanh units, since relu(x) plus relu(-x) gives |x| but tanh doesn't produce it directly, so I'm looking at a sigmoid-like indicator for the sign of x instead.

I'm trying to get |x| out of tanh units, which can't produce it directly, so I'm looking at relu(x) + relu(-x) and whether two tanh units with different biases and a large gain could stand in for the two hinges.

I'm weighing whether an exact absolute value is worth the trouble, since tanh units plateau rather than ramp and can only approximate |x| crudely over a bounded range. The hover target's dependence on |x| is only a refinement for keeping the lander higher while off-center, so I'm leaning toward dropping it.

I'm dropping the abs(x) term and setting the hover target to zero, so the altitude controller just descends toward y=0 while the angle target handles horizontal correction.

I'm checking the hover term again, since with the altitude and vertical speed both in play the sign of hover_todo depends on their relative magnitudes, so the "descend when high" intuition doesn't hold cleanly. I'll recompute the original heuristic's hover expression to see which way it actually pushes the main engine.

I'm checking the sign of the hover term again: with the target near zero and y starting high, the first part of the expression is strongly negative, so I need to see whether the vertical velocity term flips it before I can tell which way the main engine should fire.

I'm working out the sign of the hover term: since vy is negative when falling, -vy adds a positive push, so falling fast should raise the main-engine signal and fire it to slow the descent. At high altitude without fast falling, the term should stay negative, so the engine stays off and the lander can build up speed before braking.

I'm settling the hover term as -0.5*y - 0.5*vy, dropping the small hover_targ offset, and checking the sign of the vertical velocity term to see whether a falling lander pushes the main-engine signal up.

I'm settling the vertical term: since vy is negative while descending, -0.5*vy pushes the main-engine signal up when the lander is falling fast, while -0.5*y keeps it off at high altitude so it can build speed before braking.

I'm settling the hover term as -0.5*y - 0.5*vy, and the angle term as 0.5*(angle_targ - angle) minus the angular velocity, with the target clipped to ±0.4. I'm also weighing a leg-contact override that would cut the angle correction and gently stop the descent once a leg touches.

I'm adding a leg-contact override that drops the altitude term and zeroes the angle correction once a leg touches, so the lander can settle. Then I'll set the firing rule: main engine when the hover signal beats the angle signal and clears a small threshold, otherwise the side thrusters based on the sign of the angle correction. Next I'm starting to lay out the first hidden layer to compute these intermediate quantities.

I'm weighing how to keep the other hidden units from leaking into the output, since their original weights still feed the final layer. The simplest fix is to zero the output-layer connections from every unit I don't control, so only the intended ones affect the action logits.

I'm going to zero out every W3 row except the few that carry my computed features, and then set b3 to match, since the leftover original weights would otherwise leak into the logits.

I'm now settling how to control each hidden unit directly: for a chosen unit, I'd set its full column of incoming weights from the eight inputs plus its bias, so its pre-activation is fully determined by my design rather than the original random values.

Still zeroing the remaining incoming weights for the chosen layer-two units...

Still weighing how to clear the leftover column entries for the chosen units, since editing each one individually would mean hundreds of lines.

I'm thinking about plan for isolating a few layer-one units to carry the features into chosen layer-two units, since fully editing every column would take hundreds of lines, so I'm looking at whether full row replacements of the layer-one outgoing weights can do the job more efficiently.

I'm deciding to zero out all the original weights and biases and build a fresh, minimal network from scratch, using only the first few hidden units for the features I need.

I'm zeroing out the remaining weight rows so only the first few hidden units carry signal, and I'm setting the first biases to the values I need. Then I'll make the second-layer weights for those units match, clearing the entries that would otherwise leak in from the other hidden units.

I'm zeroing the layer-one and layer-two weights for the hidden units I don't control, keeping the first few units and their bias terms as the only path to the output, and scaling the feature signals up so any leftover noise from the other units stays negligible.

I'm planning to zero out W1's columns 8–63 across all input rows and clear b1's entries for those units, so the remaining hidden units get no input at all and output exactly zero.

I'm planning to overwrite W1 so the first eight hidden units get designed weights and all other columns are zeroed, then reset b1 to match, with the remaining hidden units left at zero.

I'm realizing the layer-two rows for hidden units 8–63 don't need touching, since those units are exactly zero and their weights multiply nothing. So I only have to overwrite rows 0–7 of W2, putting my designed weights in the first four columns and zeroing the rest so the other layer-two units are set purely by their biases.

I'm replacing the first-layer and second-layer rows that feed the hidden units I control, so the other units output exactly zero. Then I'm setting the second-layer biases for the first four units and zeroing the output rows for the rest, so only the designed units reach the logits.

I'm going to zero out the columns 4–63 for rows 0–7 of W2 as well, so that my custom hidden-layer-one activations don't leak into the other hidden-layer-two units. That leaves those units driven only by their biases, so they stay near zero.

I'm now checking whether the columns 4–63 of the second-layer rows need zeroing at all, since the output rows for those units will be zero anyway. If so, I can just set the first four columns and leave the rest as they are, so I only need to supply the changed entries.

I'm going through the last few weight edits: the first four columns of the W2 rows for hidden units 0–7 are set, and the remaining columns of those rows can stay as they are. For the W3 output rows, zeroing every row except the four I've designed is tedious as full-row replacements, so I'm weighing individual entry edits for the rows that need to go to zero.

I'm considering a shortcut for the hidden units I can't cleanly zero: give my chosen layer-two units large weights so their contribution dominates whatever fixed offset the other units add to the logits.

I'm noticing that the hidden units beyond the first eight would still get their bias values, and their outgoing weights feed into the second layer, so their contribution isn't truly zero. Since those second-layer units are driven by my custom features through the original weights, their activations stay bounded but hard to predict.

I'm going to zero out the columns 4–63 in rows 0–7 of the second-layer weights too, so my custom first-layer activations can't leak into the other second-layer units through the original weights.

I'm reasoning that zeroing columns 4–63 of W2 rows 0–7 would cut off any leakage from my custom first-layer features into the other second-layer units, so those units would then sit at just their small biases.

I'm settling on zeroing columns 4–63 for rows 0–7 of W2 when I replace them, which keeps the custom layer-one activations from leaking into the other second-layer units. That leaves units 4–63 with only their tiny biases, so I can skip editing W3 rows 4–63 and the b2 entries for those units.

I'm now overwriting the first eight rows of W1 and W2 with the designed values and zeroing the columns beyond them, then setting the first eight entries of b1 and the first four of b2 individually.

I'm now rewriting the first-layer weights so the designed columns stay in positions 0–7 and columns 8–63 are zeroed. I'll handle the bias vector the same way, since each full row has to be supplied with all 64 values.

I'm going to overwrite the first-layer biases so the eight designed units keep their values and the other 56 are set to zero, which makes those units output exactly zero. For the second layer, the first four columns of rows 0–7 get my designed weights and the remaining columns get zeroed.

I'm leaving rows 8–63 of W2 alone, since those hidden units are exactly zero and their weights multiply nothing. For the second-layer biases I only need to set the first four, and I'll leave the rest as they are, since the units they feed get almost no input.

I'm reasoning that zeroing columns 4–63 of W2 for rows 0–7 cuts off any effect from the custom first-layer units on hidden-layer-two units 4–63, so those units sit at just their tiny biases. That makes the leftover contamination in the logits negligible, so I can leave W3 rows 4–63 as they are and focus on the first four output rows.

I'm settling on the leftover bias values for the second layer, which contribute only tiny noise to the logits that my designed gaps can absorb. The last pieces are the output biases, which have just four entries, so replacing them in full is simple. After that I'll turn to the feature design itself.

I'm settling on a design where the first eight hidden units carry the custom features, while the second-layer units get near-linear combinations of them so the logits come out cleanly, and I'll let the clipping saturate only where it's intended.

I'm settling on a gain of 5 for the first custom unit, so that its tanh saturates near the ±0.4 clip boundary of 0.5x + vx.

I'm setting the first custom unit's gain to 5 so that its tanh saturates near the 0.4 clip boundary, which makes it roughly angle_targ divided by 0.4. Next I'm turning to the second unit, which should pass the angle through nearly linearly over the realistic range.

I'm settling on a gain of 2 for the second unit instead of 1, so that small angles around ±0.3 rad stay in the roughly linear part of tanh, and I'll undo that scaling in the next layer's weights.

I'm keeping the gains modest and leaving the exact scaling for later, since the output layer can sharpen decisions with large weights. Tanh compression at large errors is acceptable too, because it naturally limits aggressive actions.

I'm defining the first hidden layer units: one as a tanh of a mix of x and vx to capture the desired lean, one as a tanh of the amplified angle, and one as a tanh of the amplified angular velocity.

I'm defining the remaining first-layer units: one for altitude as a tanh of y, and one for vertical velocity as a tanh of vy with a gain of 2. The plan is to build the hover target as a second-layer unit from the raw y and vy features instead of folding it in here.

I'm adding the leg-contact unit as a tanh of the summed leg flags, which saturates to about 1 whenever either leg touches down. I'm also considering a couple of extra hidden units for approximating magnitudes, but I'm dropping the hover target, so those may not be needed.

I'm settling on the gain-scaled tanh units and the leg-contact feature as my first-layer set, and now I'm defining the four second-layer units: one to push left when the target angle is positive, one to push right when it's negative, one to fire the main engine when hover is needed, and a constant baseline that favors doing nothing by default.

I'm simplifying the output layer: the action-0 logit becomes a fixed baseline bias, so only three second-layer units are needed to signal left, main engine, and right. I'm now trying to shape the left and right signals so they switch on only once the target angle clears a small deadband around 0.05.

I'm writing the output logits as simple linear functions of the angle target: the left and right signals grow once the target passes a small threshold in either direction, and the main-engine logit rises with the hover need but is reduced by the absolute angle error. The nothing-action logit is the part I still need to settle.

I'm settling the output logits now: the baseline for doing nothing is zero, and the left and right signals only turn on once the angle target clears the small threshold. The main-engine logit should win when the hover need is clearly larger than the angle correction, with the leftover edge case still to sort out.

I'm settling on the output logits as linear terms: the left and right signals follow the sign of the angle target past the small threshold, and the main-engine logit is the hover need minus the absolute angle correction, so I can rely on the same threshold logic without an extra hidden unit. The only missing piece is a way to get |angle_todo|, which I plan to build from the positive part of the angle target.

I'm weighing whether to drop the |angle_todo| term from the hover logit, since getting a true absolute value out of tanh units is awkward and the two angle-correction logits already capture most of the same signal.

I'm weighing whether to drop the |angle_todo| term from the hover logit entirely, since the next step would be to keep the main engine firing on hover need alone and let the angle logits take over when the error is large.

I'm weighing whether to approximate |angle_todo| with an extra hidden unit, since a tanh of the raw angle only stays roughly proportional while the gain keeps it unsaturated.

I'm realizing I can't get a true absolute value out of tanh units alone, since that would need multiplying two signals and the architecture has no multiplicative step. I'll accept a rougher approximation for the main-engine logit rather than chase an exact |angle_todo|.

I'm simplifying the output logic: the main engine fires whenever the hover need is above threshold, otherwise the side thrusters correct any angle error past the deadband, and if neither applies it does nothing. Since every decision is re-evaluated each step, the lander should alternate between the two corrections and still land reasonably well, even if it isn't fuel-optimal. Next I need to handle the leg-contact case.

I'm adding a leg-contact signal that, once a leg touches down, suppresses the angle-correction logits so the side thrusters stop reacting, and I'm considering whether the hover term should also change in that state.

I'm adding a leg-contact penalty of 10 to both side-thruster logits once a leg touches, so they stay off after landing, and I'm leaving the main-engine logit driven only by the vertical velocity term, since y is near zero at contact anyway. I'm now writing out the final logits, starting with a zero baseline for the do-nothing action.

I'm writing the final logit expressions: the two side-thruster logits each get a penalty once a leg touches, and the angle target is built from the first-layer tanh units, with the angle and angular velocity terms feeding the correction.

I'm settling on the first-layer units for angle and angular velocity: a near-linear tanh of the angle, and a near-linear tanh of the angular velocity, keeping the gain low so the values aren't squashed much.

I'm setting the remaining first-layer units: a tanh of the height y, a tanh of the vertical velocity vy, and a leg-contact indicator built from the two leg sensors with a steep gain.

I'm defining the first hidden unit as a tanh of a blend of the horizontal position and velocity, which serves as the target-angle proxy. Then I'm forming the angle correction from that target minus the tilt and angular velocity, and the hover need from the height and vertical velocity. Both of these are just linear combinations of the first-layer units.

I'm working out the second hidden layer now: each unit will take a linear mix of the first-layer values, with the angle-correction and hover signals as the inputs. The tricky part is that the threshold-and-gain logic has to survive the extra tanh squashing, so I'm keeping the gains moderate enough that the outputs stay roughly linear.

I'm setting the output logit for the main engine as a scaled version of the hover-related hidden signal, with a threshold offset so it only fires past a small cutoff. For the angle-correction logit I'm planning to use the saturating tanh of the angle-todo proxy, with a large gain so its sign dominates the decision.

I'm routing the leg-contact signal into a hidden-two unit as well, since the output logits only read from that layer, so the side-thruster penalty can actually reach them.

I'm using the leg-contact unit as a dedicated indicator by scaling it inside a tanh, so it reads close to 1 on touchdown and near 0 otherwise. The final logits will then build on that indicator along with the other hidden-layer signals.

I'm assigning the hidden-two units their roles: one for the angle-correction signal, one for the hover signal, and one as a leg-contact indicator that feeds the side-thruster penalties. I still need to settle the output weights for each.

I'm settling the output weights for the hidden-two layer: the angle-correction unit drives the main engine and side-thruster logits in opposite directions, the hover unit drives the main engine, and the leg-contact unit penalises both side thrusters. The remaining hidden-two unit stays neutral.

I'm setting the bias vector directly: the baseline for the do-nothing action stays at zero, and the three thruster-related biases get the shared threshold offset of about -0.4.

Still working out the output biases and logit expressions: the do-nothing baseline stays competitive at zero while the thruster logits sit lower, and I'm checking that the angle-todo proxy's small-value threshold lines up with the tanh gain.

I'm checking the threshold math: at an angle-correction value of 0.05 the first side-thruster logit lands exactly on the baseline of zero, and with a larger value like 0.2 it clearly wins. The hover logit works the same way, so the cutoffs line up with the do-nothing action.

Now I'm checking the hover and angle logits against each other: both use the same gain and offset, so whichever need is larger wins the argmax, which is a reasonable tie-break. Then I'm verifying that when a leg touches, the contact penalty drives both side-thruster logits far below the baseline, so the do-nothing action or the hover action takes over.

Still setting the hidden-one weights, and the first unit's pre-activation is partway through.

I'm wiring up the first hidden layer's weights: one unit takes the horizontal position plus horizontal velocity, and the others each pick out a single state variable (angle, angular velocity, height, vertical velocity) with unit weight and zero bias.

Still writing the first-layer weight matrix: the current rows map each input to a single hidden unit, and I'm zeroing everything else.

Still writing the first-layer weight matrix, row by row: each input feeds only its designated hidden unit, with everything else zeroed.

Still writing the first-layer weight matrix, row by row: each input feeds only its designated hidden unit, with everything else zeroed.

I'm setting the second-layer weights now: one unit takes a signed mix of the first-layer units for the angle-correction signal, another takes a negative mix of the two height and velocity units for the hover signal, and a third scales the leg-contact unit strongly as an indicator.

I'm now settling the second-layer weights so that every column except the three I actually use is zeroed out, so the unused hidden-two units don't pick up stray contributions from the original matrix.

I'm worried that the untouched second-layer columns will pick up contamination: the first-layer units now carry real, possibly saturated signal, so the original weights could push many hidden-two units toward ±1, and those would then distort the logits through the original output weights.

I'm settling on zeroing every second-layer column except the three I actually use, so the untouched hidden-two units can't pick up contamination from the original weights. Otherwise the leftover values could push those units toward saturation and distort the logits through the old output weights.

I'm zeroing the second-layer entries in the first eight rows for every column except the three I'm using, so the untouched hidden-two units get no input at all.

Still writing the second-layer weights, row by row: the first two rows feed the angle-correction unit with 0.2 and -0.5, and the rest of each row stays zero.

Still writing the second-layer weights, row by row: rows 3 and 4 feed the hover unit with -0.5 each, row 5 drives the leg-contact unit with 10.0, and everything else stays zero.

I'm setting the hidden-two biases and the remaining second-layer rows: only rows 0 through 5 need editing, since rows 6 and 7 come from always-zero units. I still need to pin b2 for the three used units to zero, with the thresholds carried in the output biases instead.

I'm going back over the second-layer biases, where b2 for the three live units gets pinned to zero. I'm leaving the remaining units' original biases alone, since their tiny values won't move the logits. Next, the output weight matrix: rows 0, 1 and 3 need specific values, while the rest keep their originals.

I'm setting the third-layer weights for the three live hidden units: one pushes the first output up and the last down, another pushes the third output up, and the third unit penalizes the first and last outputs strongly. The rest of the matrix stays as it is, and I'm finishing the output biases with a shared offset of about -0.4 on the thruster logits.

I'm checking the sign conventions against the action labels: action 1 fires the left orientation engine and action 3 the right one. The logit for action 1 grows with the angle proxy when it's positive, which matches the heuristic's "angle_todo > 0.05 means action 1," and the action 3 logit does the mirror image.

I'm checking the sign convention for the angle proxy against the original formula: the weights on the first-layer units should make the proxy track the target angle minus the current angle, minus the angular velocity.

I'm rechecking the hidden-layer gain, since h1_0 = tanh(0.5x + vx) isn't fully saturated at the clip boundary, so I'll drop the 0.4 scaling and treat h1_0 as a roughly linear stand-in for the unclipped target angle.

I'm defining the angle proxy as a combination of the first three hidden units, with the target-lean term scaled by a chosen constant rather than the earlier 0.4 factor.

I'm working out the hidden-unit scaling: with K_targ at 0.8, the target lean from tanh(0.5x+vx) lands near 0.2 for typical states and only approaches the 0.4 range for larger inputs.

I'm settling the hidden-layer gain at 0.8 for the target-lean term, which makes the pre-activation for the first second-layer unit 0.4 times the target input minus 0.5 times the angle, minus 1.0, so I'm bumping that row-0 weight from 0.2 to 0.4.

I'm settling the row-0 weight on the target-angle input at 0.4 rather than 0.2, so the angle proxy reads 0.4·h1_0 − 0.5·h1_1 − 1.0·h1_2. The hover proxy stays at −0.5 on both the height and vertical-velocity units, and the tanh compression at larger heights shouldn't matter, since the goal of not firing the main engine while high up still holds.

I'm now accounting for the second tanh layer: the hidden-two units squash their pre-activation, so the threshold offset and the output scale need to be rechecked against that compression.

I'm checking that the threshold works out: with the output bias at -0.4 and the weight of 8, the logit crosses zero when the second-layer value reaches about 0.05, which is close to linear near zero, so the pre-activation itself acts as the angle proxy against the 0.05 cutoff. The extra tanh compression only softens large errors, which is acceptable.

I'm checking whether the hover threshold works out: the second output only fires when the combined height and vertical-velocity terms drop below about -0.1, which means the lander has to be falling fast enough to outweigh its height. I want to see whether that happens near the ground.

I'm checking the hover threshold against the ground: near y≈0.1 the main engine only fires once the fall speed passes roughly -0.2, while higher up it takes a much faster fall, around -1.3, before it triggers.

I'm checking whether a moderate descent speed, around -0.3 to -0.5, would ever trigger the main engine, since the hover term only fires once the fall gets fast or the lander gets low. The original heuristic has the same structure, so this is expected behavior rather than a flaw, since the thrust has to be timed to decelerate before impact.

I'm now weighing whether the tanh compression on the height and vertical-velocity units is distorting the trigger point too much, since the original heuristic was linear there. I'm considering a smaller gain on those two inputs so the response stays closer to linear over the range that matters.

I'm going to compute the hover and angle proxies directly in the first hidden layer, so the second layer doesn't stack another tanh on top and compress the signal twice.

I'm looking at whether every path from input to output has to pass through both tanh layers, which would mean the double saturation can't be avoided. So I'm thinking the way out is to keep the pre-activations small throughout, so both layers stay near-linear, and then rely on a large final gain to scale the output back up.

I'm settling on small internal gains so both tanh layers stay close to linear, and then letting a large final output weight restore the scale. That way the double saturation stays negligible, and the first-layer term for the angle proxy only saturates near the clip boundary, which is roughly what the original heuristic does anyway.

I'm scaling the angle proxy down by a factor of 8 inside the second layer, so its pre-activation stays in the near-linear part of tanh, and I'll scale the output back up at the end to recover the original threshold.

I'm reworking the angle proxy so its output stays close to linear: I'll scale the first-layer combination down before the second tanh, then restore the overall scale with a larger output weight.

I'm trying to keep the pre-activation small so the second tanh stays near-linear, scaling the output weight back up to compensate. The catch is that once the scaled input grows past about 1, the tanh saturates and the logit levels off at that maximum, so the linear approximation only holds in a limited range.

I'm settling on c = 0.1 for the inner scaling, so the second tanh stays near-linear for small angle proxies, with the output weight set to 80 to restore the original threshold.

I'm settling on c = 0.1 for the inner scaling and an output weight of 80 for both the angle and hover terms, which keeps the second tanh near-linear and restores the original threshold behavior for small inputs.

I'm checking the output bias: with the logit scaled by 80 and the inner factor at 0.1, the zero-crossing for the hover term lands at the same point as before, so the bias stays at -0.4. I'm now writing the row-0 pre-activation for the angle term with the same 0.1 scaling.

I'm setting the contact row's second-layer gain so that a touchdown pushes the two engine logits down by about 15, accepting that the tanh saturates near 0.76 and only needs an on/off response there. That means the output weights for that row come out near -20 instead of the linear scale.

Setting the contact row's output weights to -25 so a touchdown overwhelms the other logits, since the second-layer value only reaches about 0.76 there. Next I'm filling in the first-layer weights for the x row.

Still filling in the first-layer and second-layer weight matrices...

Still filling in the hidden-layer weights...

Still filling in the output weights and bias...

Still computing the first-layer activations by hand...

Still working through the hidden-layer activations by hand...

Checking the step-0 logits by hand: the left-thruster logit comes out highest at about 2.35, even though the lander is still high and falling fast. That seems off, since I'd expect it to brake with the main engine instead. The reason looks like the angle proxy picking up a strong positive value from the large rightward velocity, which pushes the left thruster ahead.

I'm reading the lander's angle target as pointing the body to counter rightward drift, and I'm thinking about how the simplified policy might fire side thrusters instead of tilting the main engine to push sideways.

Now I'm checking the original heuristic's numbers at this same initial state: the angle target gets clipped to 0.4, which leaves a sizable angle error, and I'm weighing that against the hover term to see which one wins the comparison.

I'm checking the original heuristic at this same initial state: the hover target is about 0.003 and the hover error comes out near -0.43, which is negative, so it can't win against the angle error of about 0.33. That means the original falls through to firing the left thruster, which is the same choice my hand-built policy made.

I'm checking the heuristic's choice against the state at step 40, where the lander is at y≈1.145 with a slight tilt and drift, to see whether firing the main engine there would match the original logic.

Checking the policy at step 40 now: the hidden-layer values come out to about 0.67 for the first unit and 0.82 for the height term, and the angle proxy sits close to zero, so the second-layer sum stays small and the left-thruster logit looks like it will land just below zero.

Checking the policy at step 40 again: the angle proxy comes out slightly negative, so the left-thruster logit falls just below zero. Doing nothing scores highest there, which fits a lander that's balanced and still high up, slowly falling, with no urgent need to brake.

Next I'm checking a near-landing case, with the lander low and falling at about -0.3 with no tilt or sideways motion, to see whether the hover logit climbs high enough to fire the main engine.

Now I'm checking the policy at y=0.5 with the same downward speed of -0.3, to see whether the main engine still wins once the lander is higher up.

Checking the policy at y=0.5 with the same downward speed, the main-engine logit comes out negative, so it holds fire and lets the lander fall further before braking. That timing seems right given the engine's power.

I'm checking whether the x-correction loop closes over time, which depends on the sign convention for the left-orientation engine and whether tilting it rotates the lander back toward center.

I'm checking the sign convention next: whether a positive angle means the same lean direction as in the original heuristic, and whether firing the left engine increases the angle the way I need. The angle error term should match the original formula, so I'll confirm the raw angle is used directly in that comparison.

I'm checking how large the hover-target term can get, so I can see whether the angle clip of ±0.4 is actually reachable from the tanh output.

I'm settling on a scaling constant of 0.4 instead of 0.8 for the angle target, since h1_0 saturates near 1 and that would then match the original ±0.4 clip.

Still updating the first-layer and second-layer weights for the angle terms...

I'm settling the angle target scale at 0.2 so it matches the original ±0.4 clip when the first-layer unit saturates, which means the second-layer coefficients shift to 0.02, -0.05 and -0.1. The threshold still works out the same because it depends on the overall angle term, not on how it's split across weights. Now I'm turning to the numeric first-layer weight table.

Still writing the first-layer and second-layer weight entries...

Still setting the second-layer weights and the output biases...

Now I'm writing out the full weight matrices by hand, with the final scaling at 0.2 for the angle target so it matches the original clip.

I'm filling in the remaining weight matrices now, starting with the first-layer rows and the zeroed bias vector.

Still filling in the weight rows, setting the first-layer and second-layer entries and the zeroed bias vector.

Still filling in the weight rows, writing out the 64-value lines for the first and second layers and the zeroed biases.

Still filling in the weight rows, writing out the 64-value lines for the first-layer and second-layer matrices.

Still writing out the first-layer weight rows, one unit at a time...

Still writing out the first-layer rows and the second-layer weights...

Still writing out the weight rows, filling in the zeros around the few nonzero entries.

Still writing out the weight rows, filling in the zeros and the single nonzero entry in each one...

Still writing out the weight rows, filling in the zeros around each nonzero entry.

Still writing out the zero-filled weight rows...

Still writing out the zero-filled weight rows...

Still filling in the zero-padded rows, placing the single nonzero entries in the first and fourth positions.

Still filling in the zero-padded rows, placing the single nonzero entries at their positions within each group of eight.

Still filling in the zero-padded rows, placing the single nonzero values in their positions within each group of eight.

Still writing out the weight matrices, assigning each row's nonzero entry to its position and zero-filling the rest.

Still writing out the weight rows, now the hidden-layer entries that feed the angle and height terms.

The weight matrices are nearly done, so I'm filling in the final values and assembling the edits block.

