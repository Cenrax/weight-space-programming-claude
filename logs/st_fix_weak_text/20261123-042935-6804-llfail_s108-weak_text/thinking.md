I'm trying to work out why the policy just hovers near the top instead of descending, since a weaker main engine should make it fall more, not less. My guess is it learned to fire the engine more often under the standard setup, and that habit carries over and keeps it aloft.

Still writing the controller logic...

Still working out the logits: a bias of 0.05 for the no-op, A for firing the left engine, -A for the right, and H for the main engine, so the argmax reproduces the heuristic's choice.

Still working out how the logits encode the comparisons, with a tanh-based construction that keeps the ordering exact.

Working out how the legs-contact case breaks the linear setup, since there the side engines should go quiet and the main engine should respond only to vertical speed.

I'm planning to handle the legs-contact case by making the controller prefer doing nothing once the lander is on the ground, with the main engine only firing if it is falling fast.

Still working out how to handle the legs-contact case: I'm thinking of adding a large boost to the no-op logit whenever a leg touches, so the controller stays idle on the ground, but I'm wondering whether that is too passive if the lander hits fast.

Now I'm worried about the absolute value on the hover target, since 0.55·|x| isn't linear and I'll need a way to represent it inside the network.

Still working out how to get the absolute value into the network, since |x| isn't linear and a single tanh layer can't produce it exactly; I'm considering using a second layer to approximate it.

Dropping the |x| term would make the hover target flat, so the lander would descend at the same rate wherever it sits horizontally. That's simpler to represent, but it risks touching down off the pad if it isn't centered yet. The angle control already pulls x toward zero, so I'm checking whether that alone is enough to keep it on target.

I'm working out the descent rate: if the hover target drops the horizontal term, the main engine fires once the vertical speed passes roughly the current height, so the lander should slow as it approaches the ground. I'm estimating how many steps that takes by converting the observation units back to real velocity, which gives a rough time-to-landing.

Now I'm estimating how fast the lander has to cancel its sideways drift, since vx is about 2.9 units per second and the pad is narrow. That gives under a second to correct, so keeping the hover target tied to |x| matters, and I need a reasonable approximation for the absolute value inside the network.

Still working out how to approximate |x| with tanh units, since a single tanh can't produce an even function and I'm looking at a difference of shifted tanh terms instead.

Still working out how to approximate |x| with tanh units, using a difference of shifted tanh terms that forms a bump around zero and can be scaled to roughly match the absolute value on the pad's range.

Still checking the absolute value approximation, testing a pair of shifted tanh terms against |x| at a few points across the pad's range.

I'm checking whether the |x| approximation holds up across the pad's range, since a bump of two shifted tanh terms gives roughly 0.165 at x=0.2 against a target of 0.2, and the error grows toward the edges.

Now I'm checking how to keep the main-engine and side-engine comparisons exact when the inputs pass through a near-linear first layer and then get combined in a second layer. If the second layer's pre-activations are scaled the same way for both comparisons, the threshold logic still holds. I'm also working out how much error the near-linear step adds, so I'm keeping the scale small enough that the cubic term stays around 3%.

Now I'm folding the clipped angle target into a single saturating unit, T = tanh((0.5x + vx)/0.4), so the angle term becomes 0.2T and A reduces to 0.2T − 0.5.

Still working out the layer 1 units, now writing the angle and angular velocity term as a scaled tanh with k=0.5, so it stays close to linear and can be scaled back up in the next layer.

Still working out the absolute-value approximation: the piecewise tanh pair gives a bump around zero, and I'm fitting a scale factor so it matches |x| at a few sample points across the pad.

Still working out the second layer: I'm scaling the attention-style approximation for the main-engine and side-engine logits, and the next piece is the H term built from the bump and the vertical inputs.

Still working out the logits, with the legs-contact case folded into a third layer-2 unit.

Still working out the legs-contact suppression: I'm planning to push the side-engine and main-engine logits down whenever a leg touches, and to compute the hover term as a mix of the vertical position and speed plus a small horizontal part.

I'm checking whether the hover threshold of 0.05 holds when the lander rests on the pad, since y could sit slightly negative from leg compression and the |x| term adds a bit on top. If H stays under 0.05 at rest, the controller won't keep firing once it has landed.

Still checking the legs-contact weights, since the main-engine threshold on the ground depends on how high H sits when the lander is resting.

Now I'm weighing how much the 20% weaker main engine changes the thrust, working from the impulse per step and the lander's mass.

Now I'm working out the mass from the polygon and leg areas, which comes to roughly 4.96. With the 20% weaker main engine, the upward acceleration drops to about 14 units/s² against gravity's 10, so the net lift is smaller but still positive.

I'm checking whether the hover feedback still works with the weaker engine, since the target descent speed scales with height and the lander would need to brake hard near the ground. At this height the required braking distance is close to the available margin, so the feedback has to respond early as the lander gets lower.

I'm checking whether the lander can actually track the descent target with the weaker engine, since the target speed shrinks with height and the required deceleration at higher altitude seems to exceed the roughly 4 units/s² of braking the engine can provide. That suggests it would fall faster than the target at first and then fire continuously, so I'm looking at how the margin changes as the lander gets lower.

Working through the feasibility of the controller: starting from rest at height 1.4 under gravity, the firing threshold is crossed after about 0.7 seconds, with the lander already descending faster than the target speed.

Checking whether the lander can still stop if it starts with a downward kick, since an initial vertical speed near -4 units/s would eat into the 0.78 units of spare height and leave it falling faster than the controller expects.

Checking the takeoff from a downward kick: with a starting vertical speed near -0.54 in the observation units, the controller fires once the speed outruns the height target, around t≈0.35s. At that point the lander is falling at about -7.5 units/s with roughly 7.3 units of height, and full thrust can brake it to a stop in about 7.0 units, leaving only about 0.3 units of margin.

I'm considering a gentler descent target, so the feedback asks for a slower speed as the lander gets lower, which should give it more room to brake before touching down.

I'm switching to a gentler descent target, with the vertical-speed gain raised so the lander aims for a speed near -0.5 times its height. That keeps the deceleration it needs below the roughly 4 units/s² the weaker engine can supply, and should touch down at a soft speed of about 0.4 units/s.

Checking the hover target near the ground: if the target height sits above the actual height by more than a small margin, the controller keeps firing and the lander hovers instead of settling, so I'm working out the threshold where that happens.

I'm weighing whether to soften the vertical-speed gain from 0.5 to 1.0, which would roughly halve the target descent speed and keep the main engine's priority in proportion. I'm not sure the original network's hovering near y≈0.85 is the root cause of the failure, so I want to check that before I change the gains.

I'm considering why the policy hovers instead of descending, since a weaker main engine should make it fall more. Rather than a clean descent, the net seems to fire the main engine often enough to hold altitude near 0.8 and drift sideways, so it never commits to landing.

I'm checking the angle target the heuristic uses, which pulls the lander toward center with a gain of 0.5 on position and 1.0 on horizontal speed, capped at ±0.4. I'll trust those signs since they match the official heuristic, though the trace at t=50 doesn't clearly confirm them.

Now I'm checking the heuristic's angle and hover targets: the angle target blends position and horizontal speed with gains of 0.5 and 1.0, clamped to ±0.4, and the hover target scales with the absolute horizontal position. I'm also confirming that once both legs touch the ground, the controller zeros the angle term and only damps the vertical speed.

I'm checking how the angle target pulls the lander toward the center, since a positive horizontal offset should tilt it so the main thrust pushes it back left. With the weaker engine the horizontal correction is smaller, but it should still be enough.

I'm settling on a heavier vertical-speed gain of 1.0, since doubling it roughly halves the target descent speed and keeps the main engine's priority in check. I'm also checking whether a stronger hover term could starve the main engine, but the heuristic's thresholds look like they should keep things balanced. Now I'm working through the layer-1 values.

I'm settling the scaling for the controller's two inputs: the hover term gets a scale of 0.25, so its tanh stays roughly linear over the range of height and vertical speed, and the angle term gets a scale of 0.5.

Still writing the layer-2 formulas, with the angle term getting a 0.2 weight on the target signal and the hover term scaled by 4.

Still writing the layer-2 weights for the two tanh units.

Still writing the layer-2 weights for the output units.

I'm now looking at how to clear out the other weights, since the second-layer columns for units 0 to 2 still pick up inputs from every first-layer unit, so each of those rows needs zeroing apart from the ones I'm using.

Next I'm swapping out the first-layer weights: I'll replace the rows for the unused units with zeros, so only the units I'm using feed the second layer.

Still writing the layer-1 weights, setting up the unit for the lander's vertical speed and height.

Still working out the layer-1 weights, checking the sign and scale of the vertical-speed term so the hover target stays in proportion to the main engine.

Checking the landing threshold now: the main engine fires on contact once the vertical speed drops below about -0.11. Some bounces will break leg contact and might trigger the side engines, but that should be fine.

Working through the lander's thrust choice now: the side-engine angle term has a small contribution near the start, while the main engine waits until the hover target clears that angle term, which means the vertical speed has to drop to roughly -1.0 before it fires.

Still writing the first-layer weights, setting up the unit that combines position and angle.

Still writing the weight matrices, filling in the first-layer rows and biases for the units I'm keeping.

Still writing the weight matrices for the policy network, setting the remaining third-layer rows and biases.

Writing out the weight rows now, filling in the 64 entries for each one.

Still writing the weight matrices, filling in the remaining first-layer and second-layer rows and the bias vectors.

Still writing the weight matrices, filling in the remaining rows and the third-layer output weights for the policy.

I'm settling the weights by hand now, so that the main engine's firing depends on the vertical speed and the hover target, and I'm writing out the rows for the second and third layers.

