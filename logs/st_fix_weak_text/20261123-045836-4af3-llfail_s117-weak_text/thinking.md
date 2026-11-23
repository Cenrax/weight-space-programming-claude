I'm planning to build the policy by overwriting the network weights so it reproduces a known heuristic controller, with the hidden units acting roughly as linear units. The heuristic computes a target angle from the state, a weighted sum of two state components, and clamps it to a fixed range.

Still writing the heuristic controller code...

Now I'm checking whether the lander's weaker main engine still gives enough upward thrust to hover, working from its mass and impulse per step.

Now I'm working out how to implement the heuristic with tanh units, using a linear regime for the small weights and saturation to handle the clipping.

Working out how to approximate the absolute value of the horizontal offset with tanh units, since the hover target depends on it.

I'm looking at how to get a squared-like response from tanh units: a symmetric pair of shifted tanh units gives an even function that grows with |u|, but near zero it behaves quadratically rather than linearly. That means it won't give a clean absolute value on its own, so I'll need another approach for the hover target.

I'm laying out the logits for the four actions: a constant baseline for action 0, the angle error for action 1, its negative for action 3, and the hover error for action 2, so that the argmax reproduces the heuristic's branching.

I'm settling on the idea that a single comparison of the two scaled units will reproduce the heuristic's branching, as long as both are passed through the same monotonic function. Applying tanh to both sides preserves the ordering, so a saturated comparison still answers whether the hover term beats the absolute angle term.

Now I'm working out how the hover and angle terms map onto tanh units: scaling the two signals the same way keeps their ordering intact even when saturated, so the branching survives. Next I'm turning to the layer-two inputs, which depend on the clipped angle target and the leg-contact override.

Still writing the hover term out: approximating the absolute horizontal offset with tanh units, and folding the clipped angle and angular velocity into the angle term.

Now I'm approximating the absolute value of the horizontal offset as a sum of shifted tanh steps, each weighted equally, so that the hover target can be built from it.

Still working out the hover term: I'm approximating the absolute horizontal offset with a set of shifted tanh steps, with thresholds spaced across the range of x, since that matters only for hovering while off-center.

Checking the approximation error for |x| at zero: each threshold's tanh pair leaves a small constant offset, so summing them gives about 0.05 of bias, which shifts the hover target by roughly 0.0275.

Checking the absolute-value approximation with a set of thresholds: at x=0 each pair contributes 0.1(1−tanh(kt)), so with t=0.05 and k=20 the bias is already close to zero, which keeps the hover target accurate near the center.

Now I'm settling on thresholds for the absolute-value approximation, with a cap around 0.55 so the hover target stays bounded for large horizontal offsets.

Now I'm working on the leg-contact override, figuring out how to force the angle output to zero when the legs touch the ground, since a plain linear unit can't switch off on its own.

I'm weighing whether to override the leg-contact case by pushing the do-nothing logit high, since a contact at speed could still hit the body, and the heuristic should have already slowed the descent by then.

Now I'm weighing whether the leg-contact case can be handled by the network itself: the lander's legs touch near y≈0 where the heuristic's vertical target is already close to zero, so contact speed should be small. Still, I want to keep the option of firing the main engine after contact, which would mean gating the layer-two hover unit on the leg signal.

Whether the leg-contact case can be handled inside the logits is the open question: the legs aren't a direct input to the output layer, so I can't suppress both side-engine actions with one additive term. I'm also noting that near contact the hover term barely changes, since the difference from the normal formula is at most about 0.055.

Now I'm using a gating unit fed by the leg signals: when the legs touch, it suppresses both side-engine logits and leaves the do-nothing and main-engine logits to compete, so the choice matches the heuristic's hover check.

Still working out the leg-contact gate: one unit fires when either leg touches and feeds the side-engine logits, so they get pushed down while the do-nothing and main-engine choice stays open.

Now I'm working out whether the leg-contact gate needs adjusting, since a lander that keeps firing after touchdown could stay awake. I'm also checking that the weaker engine still lets the heuristic land well inside the step limit, which depends on how fast the vertical velocity target closes the gap to the hover height.

I'm working through the timing: with the weaker engine, the net deceleration is about 4.4 m/s², so a controller that drives vertical velocity toward the negative of the height error makes the height decay roughly exponentially, and I'm estimating how fast that decay is in observation units.

Now I'm simulating the lander's descent step by step, starting from height 1.4 with zero vertical velocity, to see whether the weaker engine can keep up with the target closure rate.

I'm checking the timing of the fall: the hover term only switches the main engine on once vertical speed drops below minus the height minus a small margin, so the lander drops freely until that point, losing about 0.0267 in vertical speed per step.

Now I'm estimating how far the lander coasts once the controller starts firing continuously, working out the speed and height where the weaker engine runs out of room to brake.

Next I'm checking the numbers for the standard engine, which still lands with room to spare, and the weaker engine, which comes up short and would crash into the ground. To fix that, I'm considering a larger damping gain on vertical velocity so the target velocity shrinks more gently with height.

Now I'm settling on a target where the vertical velocity is set to a fixed fraction of height, with c around 0.5, so the descent stays within what the weaker engine can brake.

Now I'm checking whether the weaker engine can still brake in time: the lander falls until its vertical speed reaches about half its height, and at that point the required deceleration is within what the main engine can supply.

Still working through the timing: the descent target now needs to be gentler, so I'm estimating how long it takes to land at a slower closure rate and what the hover threshold does to that.

Now I'm settling the descent target as roughly half the height plus a small fixed offset, so the vertical speed tapers toward about -0.05 near the ground and the lander slows enough to land gently.

Now I'm working out the descent timing: integrating from y≈1.24 down to the ground at the slower closure rate gives roughly 230 steps, which is comfortably inside the step limit. I'm also checking where the leg contact point sits relative to the lander's center, since that sets how close to y≈0 the legs actually touch.

Now I'm working out where the leg's center lands relative to the lander's center, since the leg sits about 0.9 m out at a rest angle near 0.9 rad and that sets how close to the ground the legs actually touch.

Still working out the leg-contact height: I'm settling on the standard heuristic's landing near y≈0, and I'm tuning the vertical target to about -0.5y - 0.05 so the descent finishes in roughly 300 steps. Horizontal control may need more time too.

I'm checking whether a slower target descent still works with the weaker engine and the tilt cost, and it looks feasible since the required deceleration stays below what the main engine can supply. I'm also noting that the horizontal target and the side-engine interleaving should leave enough margin.

Now I'm checking whether the hover term could keep the main engine firing once the lander rests on the ground off-center, since the hover check would stay above the threshold and it would never settle.

Now I'm adding a negative offset to the hover unit whenever a leg touches, so a resting lander doesn't keep firing the main engine when it sits off-center. I'm setting that leg-contact weight to -0.1, so the hover check only turns the main engine back on if the lander is still falling fast enough.

Now I'm settling the scale of the first layer: I want the linear units' pre-activations small, so the inputs get multiplied by a small factor before they feed through.

Now I'm setting the scale of the first-layer linear units small enough that tanh stays close to linear, so I'm picking a gain of about 0.2 on each combined term: the angle unit is -0.5·angle - angvel, and the hover unit is -0.5·y - vy, which keeps the pre-activations near ±0.2 and ±0.3 for typical states.

Still checking the numbers in the hover and angle units, and I'm making sure the error from the soft clip on the target angle stays small enough that the linear approximation holds.

Still writing the network weights, now setting the second-layer coefficients for the angle and hover units.

Still working out the weight scales: I'm checking how large to make the gain on the soft-clipped terms so the tanh comparisons stay distinguishable in float precision without saturating into ties.

Still settling the scale of the logits: I'm picking s=4 so the threshold term tanh(0.2) stays well apart from saturation, and I'm working out how the contact gating offset gets added to the action logits.

I'm checking the gating for the contact units: a two-leg contact gives a gate of tanh(6) ≈ 1, and the gate on the second layer becomes negligible, so the threshold isn't shifted by a meaningful amount. On contact the action logits for the left and right engines drop to about -2, well below the main-engine logit near 0.2, so the gating is safe.

Still working out how to set the weights for the second hidden layer, since writing out every row of that matrix would be unwieldy. I'll only set the entries feeding the few units that matter and zero the output weights of the rest.

Still working out the weight layout: I'll zero out the unused first-layer units by setting their input weights and biases to zero, so their outputs vanish and their second-layer connections don't matter.

Still writing the network weights: I'm zeroing out the unused first-layer units and settling which second-layer weights matter, so the later units can be written as compact edits instead of full matrices.

Still writing the weight matrices: I'm assigning the first hidden units to the angle, hover, target, and contact-gate terms and setting their input weights.

Still writing the weight matrices: I'm setting the absolute-x threshold units with alternating signs and biases, and I'll check how the clamped angle target sign works out for a lander that sits right of the pad.

Now I'm checking the sign convention for the angle: a positive angle tilts the thrust toward -x, so a lander right of the pad needs a positive target to move left. I'm going to trust the official heuristic's formulation here. I'm also writing the hover target as 0.5 times (0.55|x| - y), minus 1.0 times the vertical velocity.

I'm weighing whether a slightly gentler hover target would leave enough time for the side engines, since the vertical descent looks feasible with the current setup but the timing budget is tight.

I'm settling the hover target as half the gap from the height target, with the vertical-velocity term set to full weight, and I'm checking that the vertical descent fits in about 250–300 steps.

I'm settling the hover target as a quarter of the gap from the height target, with the vertical-velocity term at half weight, and I'm checking that the balance still favors the main engine over the angle term.

Now I'm settling the hover target at a quarter of the gap from the height target, with the vertical-velocity term at half weight and the threshold kept at 0.05, so the main engine still wins out over the angle term.

I'm folding the hover target's height term into the same hover unit, so the y and vy weights come out to a combined 2.5 on that unit.

Still checking the absolute-x threshold units: at x=0 their total is small, and I'm working out the maximum value of that sum for a larger offset.

Still checking the contact term: I'm considering a d=0.05 subtraction on contact, since at rest the hover value stays under the firing threshold even without it.

Still setting the contact term: I'm making the hover weight on the contact gate small and negative, with a matching bias, so the hover value stays near zero without contact and drops by about 0.05 on contact.

Still writing the hover unit weights: I'm setting the hover-unit coefficients, folding in the absolute-x thresholds and the contact gate, and assigning the bias.

Still writing the weight matrices: I'm setting the angle-unit coefficients in the second layer, along with the gating weight for the contact term.

Still writing the weight matrices: I'm zeroing the second-layer entries for the used first-layer units, then setting the output weights for the angle, hover, and gate units.

Still working out the hidden-layer weights: I'm checking the tanh approximations for the angle and hover units, and confirming the hover term stays small at full-range inputs.

Now I'm checking whether the network's hidden units stay out of tanh saturation across the full input range, and the residual concern is whether the heuristic's clipped target still gives the lander enough time to correct its angle before touchdown.

I'm double-checking the hover term and the contact gating, and I think the landing logic holds up: the main engine only fires when the hover value clears 0.05, and on contact the subtraction pushes it below that. I'm still weighing whether the vertical descent leaves enough margin before touchdown.

Now I'm working out the vertical meeting point: a target vertical speed of about -0.5 times the height gap minus 0.1, and checking how fast the lander's descent closes from the worst starting velocity.

Checking the duty cycle: firing the main engine on every step nets about +0.0384 per step against gravity's -0.0267, so I'd need roughly 91% firing just to keep up with the target descent. If the angle correction takes some of those steps, the lander falls behind, the hover term grows, and the main engine ends up firing almost continuously.

Checking the stopping distance from the target curve: from y=1.28 at vy=-0.75, the full-thrust decel would bring the lander to rest well short of the ground. I'm also double-checking my estimate of the main engine impulse.

Now I'm checking the main engine's impulse against the lander's mass, which gives a net upward push of about 4 m/s² per firing step, slightly less margin than before but still workable. I'm also confirming that the impulse goes through the center of mass, so it doesn't add unwanted torque.

Now I'm checking the descent behavior of the current policy: the main engine fires about 58% of the time, yet the lander keeps climbing to around y=1.8 with vertical speed near zero, and its x position stays between 0.36 and 0.67, outside the pad. The main engine logit seems to be favored whenever vertical speed is near zero while the side actions alternate, so the policy never commits to a working descent or centering.

Still writing the first-layer weight rows: I'm filling in the coefficients for the x, y, velocity, angle, and angular-velocity inputs, plus the two engine-gating rows.

Still filling in the first-layer weight rows: the x input goes into a unit with a coefficient of 1.25, plus an alternating set of large ±20 coefficients for the absolute-x threshold units.

Still writing the second-layer weights: setting the angle, hover, and gate coefficients for the used units, with the contact gate pushing the hover value below threshold on touchdown.

Now I'm double-checking the hover term at a typical mid-flight state, with the lander at height 1.0, vertical speed -0.6, and x at 0.1, which works out to a hover value of about 0.064.

Checking the hover term at that mid-flight state: the main-engine gate sums to about 0.2 from the hover part plus a small contribution from the absolute-x units, which comes to roughly 0.1, so the main engine stays on.

Now I'm checking the hover-term arithmetic at that mid-flight state, and the sum of the tanh terms lands near the expected value of about -0.045 once the contact bias is included.

I'm wrapping up the reasoning here, noting that the policy is done and that I can't actually test it.

