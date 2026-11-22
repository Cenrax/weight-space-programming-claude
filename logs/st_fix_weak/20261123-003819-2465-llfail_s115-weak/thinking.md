I'm trying to work out why the policy keeps hovering: it fires the main engine about 73% of the time and never descends. A weaker engine should make descent easier, so the fix isn't simply less thrust. I'm checking whether the hover comes from the engine power against gravity and the lander mass.

The heuristic in gymnasium's lunar_lander.py computes an angle target from the horizontal offset and angular velocity, plus a hover target proportional to the horizontal offset, and then turns those into engine choices. Since the policy is hovering at about 73% main-engine firing, I'm considering whether replacing the network with that known controller would be a more dependable fix than trying to retune the policy.

Still working out the hidden-layer design for the heuristic, specifically how to get the abs comparison and the clipping through tanh units.

I'm working out how to approximate the heuristic's angle and hover terms with tanh units in the first hidden layer, using saturation to handle the 0.4 clipping. The absolute value of the horizontal offset is the awkward part, since tanh can't produce a ReLU-like |x| in one layer, so I'm thinking about how a second layer could combine paired units to get it.

I'm settling on the logit layout now: the hover action wins when its term exceeds both the 0.05 threshold and the absolute angle term, the two angle actions take the sign of the angle term, and the default action covers the rest. That means the output layer only needs h2 to carry angle_todo and hover_todo linearly.

Still working out the hover term: I'm writing the second-layer units so the absolute horizontal offset can be built from paired units and the angle and hover targets come out roughly linear.

I'm working out the absolute value of the horizontal offset, which tanh can't give directly in one layer. One idea is a pair of shifted tanh units whose sum is even in x and grows with |x| near zero, so the 0.55|x| hover target can come out of the second layer.

I'm working out how to approximate the absolute horizontal offset in the hover term, since a single tanh layer can't produce |x| directly. One option is to split the hover target into separate second-layer units, so the linear vertical part and the |x| part simply add in the logits.

Checking the |x| approximation now: a pair of shifted tanh units, one on each side, sums to zero at the origin and saturates for larger offsets, so I'm testing how close that sum gets to 0.55|x| at a few sample points.

I'm checking how to get the absolute value of the horizontal offset through tanh units, since the hover target needs it. A shifted pair of tanh units gives an even, saturating curve that approximates |x| near zero, and I'll pass that through the second layer linearly.

I'm checking how the hover term's scale interacts with the tanh approximations: small inputs keep the layer-two units close to linear, so the logits compare correctly. I'm worried that once both hover and angle terms are large, saturation could distort the comparison, but I'll keep the scale modest to avoid that.

Now I'm checking the ranges of the hover and angle targets, with the layer-two scale chosen so tanh stays near its linear region.

Since the tanh outputs at layer two are monotone, comparing L2 against L1 and L3 gives the same result as comparing the underlying hover and angle values, so the layer-two compression doesn't change the argmax. The remaining question is how to get a single unit to carry the |x| part of the hover target, since that's the piece I haven't settled.

Working out the layer-one scaling now: a small scale on the y and vy combination keeps tanh nearly linear, and the layer-two weight can then restore the magnitude.

I'm handling the case where the legs are touching the ground, since the usual angle and hover terms shouldn't apply there. In that state the hover target reduces to just the vertical velocity term, so the main engine only fires when the lander is falling faster than about 0.1. Without a gate, the usual formula would still add an |x| contribution near the pad, so that part needs separate handling.

I'm working out how to gate the angle term when the legs touch the ground, since the heuristic zeroes it there to keep the side engines from firing and holding the body awake. Without that gate, the angle target would stay nonzero on the pad and the lander would never settle. A separate gating unit that pushes the hover threshold up on leg contact looks like the way to get that behavior.

I'm considering a gate unit G that is near 0 or near 1 depending on leg contact, and adding a large boost to the do-nothing logit when it's on, so the side engines stay quiet on the pad. The open question is how big that boost has to be so it beats the side actions without blocking the main engine entirely.

I'm making the leg-contact gate a large additive boost to both the do-nothing and hover logits, so the side engines stay quiet on the pad, and then checking how the hover term reduces to roughly -0.5 times the vertical velocity there.

I'm checking whether the hover term could still fire on the pad after landing: if the |x| part of the hover target stays in the second layer, a lander resting at x≈0.2 might keep getting a positive main-engine signal and never settle. I'm considering having the leg-contact gate also subtract that horizontal contribution from the hover logit.

I'm considering whether the leg-contact term should shift the hover logit down by a fixed amount per touching leg, so the main engine doesn't keep firing once the lander is on the pad. That would mean the landing speed threshold for the main engine to fire rises to roughly -0.5 vertical velocity, which is faster than the heuristic's -0.1, so I'm checking whether that's still a safe touchdown speed.

I'm settling on a leg-contact shift of about -0.06 per touching leg, so the hover logit stays below the do-nothing threshold at rest with x around 0.2, and then checking whether the remaining y term changes that.

I'm adding the leg-contact gate as a large boost to both the do-nothing and hover logits, and I'm wiring the gate unit G with weight 2 into both of those outputs, so the side engines stay quiet once the legs are down.

I'm setting the leg-contact gate as a tanh unit on the summed leg inputs, so it sits near -1 in flight and near +1 with legs touching. That gives a signal that flips sign, which would wrongly suppress the main engine during flight, so I'm remapping it to a 0-to-1 range before feeding it into the output layer.

I'm adding a shift on the hover unit for leg contact, roughly -0.08 per touch, so the main engine stays off on the pad even with a small horizontal offset.

I'm making the hover shift on leg contact: a negative weight from the leg gate into the hover unit, set so the shift is about -0.08 when touching and zero in flight, so the main engine stays quiet on the pad even with a small horizontal offset. I'll check whether a larger shift is needed once the remaining landing-speed behavior is taken into account.

Checking whether the weaker engine still lets the heuristic work: I'm estimating the main engine's per-step impulse from its power and the nozzle offset, and I want the lander's mass from its polygon area to compare against it.

Checking the lander's mass against the main engine's per-step impulse: at 10.4 power, the net upward push per step comes out smaller than it was at 13, so I need to see how much that changes the hover margin.

I'm estimating the main engine's net upward push at the weaker power, coming out near 0.28 m/s per step against gravity, and that gives a thrust-to-weight ratio around 1.4 rather than 1.75. That ratio roughly matches the observed hover rate, so the weaker engine looks like the cause. I'm wondering whether the heuristic's gains still hold with that smaller braking margin.

I'm checking the heuristic's velocity scaling: the observed vertical speed is about 0.1333 times the physical speed, and the hover term depends on how far the lander sits above the target. At equilibrium that puts the descent rate near the height above target, which at y≈1.4 would mean a fairly fast sink.

I'm checking whether the weaker engine can still track the heuristic's descent: with the vertical speed scaling, the exponential approach implies a deceleration of about Y/τ² at height Y, which at 9 m already exceeds the roughly 4 m/s² of braking the 10.4-power engine provides. The initial descent starts slow, though, so the lander may still have time to settle before that limit bites.

Now I'm checking the starting conditions: a 9.33 m initial height above the landing level and a random initial velocity from the one-step force kick, which matches the observed vertical speed of about -0.53. I'm working out the hover rule from the controller's threshold, and it looks like the descent would only begin to stall once the lander's height gets small enough.

I'm turning the threshold into a sliding surface: the fire condition becomes a velocity limit of about -1.125 times the height above target minus 0.75 m/s, and I'm checking whether the weaker engine can hold the lander on that line.

I'm working out whether the lander reaches the ground under the sliding-surface rule if it starts falling fast. Starting from about 9.3 m with a downward speed of roughly 4 m/s, I'm solving for the time when the free-fall path crosses the surface the controller fires along.

I'm checking whether a 3.9 m/s impact would actually be survivable for the legs, since the body might hit the ground before the springs absorb much of it.

I'm working out the sliding surface: if the fire condition is a velocity limit of -kY - c, then the weaker engine can only track it while k²Y + kc stays under its braking margin, so I need a gentler slope than the current one.

I'm checking whether a gentler slope on the sliding surface keeps the lander's fall within what the weaker engine can brake, so the descent time stays reasonable and the landing speed stays low.

I'm settling on a gentler sliding surface, since the current slope would make the lander fall faster than the weaker engine can brake. With the surface's slope reduced, the free-fall phase should be manageable, and the horizontal control still works because the tilted thrust stays useful.

I'm settling the fire condition as a linear rule in observation units, with the sliding surface's slope set to about 0.444 on height and a velocity offset, so the hover term becomes a scaled height error minus the vertical speed term.

I'm settling the gain split: picking a smaller slope and a larger velocity weight so the fire threshold lands near a final descent speed of about 0.6 m/s, and checking whether that keeps the main engine's priority higher when falling.

I'm checking how the leg positions map to the observed height, assuming the landed state sits near zero, and the heuristic does land, so that baseline looks right. I also want to confirm that each main-engine step adds a small net upward change while a no-fire step takes away a fixed amount, which should keep the sliding behavior manageable.

I'm now checking the hover-versus-angle priority: if the side-engine term outweighs the hover term, the main engine won't fire and the lander will fall, which the weaker engine makes riskier. I'm also looking at how the horizontal angle target is set from the x position and velocity, and how the sign works out for a lander that is right of the pad.

I'm checking how the main engine's impulse direction maps onto the angle, and that a positive angle pushes the lander left toward the center when it sits right of the pad. I'm also noting that the heuristic tends to land within the pad, though the weaker engine leaves less horizontal authority, which makes the hover target's 0.55|x| term more important.

I'm settling on a way to get the absolute value of the horizontal offset from the network's features: two tanh units, one on the offset and one on its negation, whose sum is even in x. Next I'm picking the steepness and bias so that this sum approximates 0.55|x| over the range from 0 to 1.

I'm checking the |x| approximation numerically: with steepness 3 and the tanh pair, the sum stays near zero for small offsets and levels off near 1.5 for larger ones, so it tracks 0.55|x| reasonably well over the pad range.

I'm settling the approximation for the absolute value of the horizontal offset: a scale of about 0.3 applied to the sum of the two tanh units and their bias, which tracks the 0.55|x| target closely enough across the pad range.

Now I'm checking the angle target: it comes from the horizontal offset and velocity, and I'm wondering whether to change the side-engine gains for the weaker engine.

Next I'm setting the weight matrices so that only the new hidden units feed the output, and working out the gains needed to get the absolute-value term from the first layer's features.

Working out how to zero out the unused hidden units in the first layer, since editing every column one entry at a time would mean hundreds of separate changes.

I'm zeroing out the unused first-layer units by replacing their weight rows and bias with zeros, so only the units I'm keeping feed the second layer. Then I only need to set the few connections from those kept units into my new second-layer units, and clear the output rows for everything else.

Now I'm assigning the first-layer units: one tanh unit tracks the clipped angle target from the horizontal offset and velocity, and the rest will handle the angular-velocity damping term.

Still setting the weights for the first-layer units, scaling the angle and hover terms down so the tanh arguments stay in a near-linear range.

Still setting the first-layer weights for the abs-value pair and the leg gate, so the unused units output zero.

Still setting the weights for the second-layer units, using the abs-value and leg terms to fill in the hover unit's inputs.

Still setting the bias for the leg-contact term, so the shift cancels in flight and flips sign on contact.

I'm working out the descent surface and the time it takes to reach the ground, using a decay estimate of about 4.3 seconds from 1.4 above the pad.

Now I'm checking how much the descent surface's velocity threshold has to give at the start: from 1.4 above the pad it lands around -5.25 m/s, so a -4 m/s start only spends a brief moment in free fall before the surface takes over.

I'm settling on k=0.4 for the descent rate, since a tilt of 0.4 with the main engine gives a vertical net of only about 2.9 m/s², and the side-engine steps will steal some of that firing time.

I'm settling the descent rate at 0.4 and checking the landing time from 1.4 above the pad, which comes to roughly 4.9 seconds. That leaves a comfortable margin on the required deceleration. I'm also weighing whether a smaller hover gain lets the side engines take priority over the main engine.

Now I'm fixing the hover-term coefficient at 0.2225 against a vertical-speed weight of 0.625, and setting the constant offset so the leg-contact shift lines up with the threshold.

I'm setting up the third second-layer unit for the gate term, and checking that the hover threshold behaves sensibly at the pad's edge and in flight.

Still setting the weights for the output layer, assigning the abs-value and hover units to their outputs and the leg-gated unit with a constant offset.

Still setting the weights for the third second-layer unit and checking how the main-engine threshold holds in flight and on contact.

Checking the angle target next: at an offset of 0.15 with zero horizontal velocity, it comes out to about 0.075, and I'm seeing whether my approximation still keeps the lander from drifting past the pad edge.

Checking the slow drift correction near the pad: the heuristic's tilt target at a small offset is still enough to keep the lander mostly within the pad. I'm also confirming that once it lands, no engines fire and the lander can go to sleep, and that a single leg touching with a tilt doesn't change things compared with the heuristic. The remaining question is whether the tanh approximation for the vertical-speed term stays well-behaved at large negative velocities, and it does, since the argument stays under 0.1 in the range I care about.

Now I'm filling in the weight matrix rows, setting the few nonzero entries for the first layer and leaving the rest at zero.

Still filling in the remaining first-layer rows with the specific weights and biases.

Setting the second-layer weights now: the abs-value unit, hover unit, and leg-gated unit each get their specific inputs. I'm also zeroing every other entry from the first-layer units into the second layer, so nothing unintended leaks through.

Checking the bias for the in-flight hover term at zero offset, where the two tanh units sum to about 2t, and confirming the constant against the leg-contact shift.

Now I'm settling the third-layer biases so the main engine fires only when the hover term is above a small threshold, and I'm noting that the bias on the main-engine output is what pushes the policy to keep hovering instead of descending.

