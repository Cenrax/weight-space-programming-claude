I'm going to set the weights by hand rather than train, starting from a heuristic lander controller as the template. The heuristic computes a target angle from the position and angular terms, clips it, and derives a hover target and an angle error from the state.

Still writing the heuristic controller as logits...

I'm checking how the leg-contact case fits in: the override sets the angle term to zero and makes the hover term depend on vertical velocity, which is a gated switch that tanh could only approximate with large weights. I'm weighing whether to model it or simply drop it.

I'm checking what happens at rest after a leg landing: with the override gone, the hover term could still fire the main engine for moderate horizontal offsets, and any firing wakes the lander. So the policy needs to output zero consistently once the lander is settled on the pad.

Now I'm setting up the tanh layers so that each one stays in its near-linear range, with the error from linearizing tanh staying tiny at small inputs.

Now I'm writing out the clip unit: a tanh of the combined angle-target term, scaled so it approximates the clipped target. Next I'm setting up a second unit for the negative angle error and angular velocity, with a small gain to keep it near-linear.

Working out how to get the absolute value from tanh: it's an odd function, so a single unit can't produce |x| directly, and I'm considering whether a second layer can build an even shape from biased tanh units.

Still working out how to get an absolute value from tanh units, since tanh is odd and can't produce |x| directly.

Still working out how to get |x| from tanh units, so I'm considering a sum of shifted tanh differences: each pair is even in x and forms a bump, and stacking them with increasing offsets could approximate the absolute value.

Still working out the absolute value: the plan is to approximate |x| with a quadratic from shifted tanh pairs, though it may undershoot at larger offsets.

Working out the absolute value as a staircase: a sum of shifted tanh pairs, each acting as a step that switches on once |x| passes its threshold, so that summing them with equal steps approximates |x|.

Still working out the absolute value, since a staircase of shifted tanh steps spaced evenly should approximate the linear ramp, with the sharpness of each step set by the slope parameter.

Now I'm working out the absolute value as a sum of shifted tanh steps, about ten units spaced evenly, so it approximates |x| well enough for the hover term. Leg contact still needs handling: on contact the angle term should drop to zero and the hover term should depend only on vertical velocity, and I'm thinking about how to gate that with large biases.

Still working out the gating for leg contact: the idea is a layer-2 unit that saturates to about 1 when either leg touches down, and uses it to push both angle logits down to the same negative value.

Now I'm checking whether the side-engine suppression on leg contact holds, and that the hover term reduces to just the vertical-velocity part once the legs touch down.

Now I'm checking whether to suppress all three engines on leg contact, since the main-engine hover term would fire at rest and a small side-engine nudge might still wake the lander.

Still checking the contact case: the main engine's hover term would fire at rest once the legs touch, so I'm leaning toward cutting all three engines on leg contact.

Still writing the heuristic controller in code, so I'll describe its next part as the angle target being clipped to plus or minus 0.4 and the hover target scaling with the absolute horizontal position.

Still writing the heuristic as code, so I'll describe the gating part: when either leg touches, the angle term drops to zero and the hover term reduces to just the vertical-velocity part.

Still working through the heuristic's leg-contact branch: the plan is to zero the angle term and reduce the hover term to just the vertical-velocity part, and I'm weighing whether to cut all three engines on contact so a resting lander doesn't get pushed back into firing.

I'm thinking about gating the leg-contact override inside the network: rather than multiplying, I could use a tanh unit whose input is the hover term minus a large constant times the contact signal, so it saturates to a fixed value on contact and stays linear otherwise.

Still working out the contact gating: I'm using a contact indicator unit with weight one over two alpha, so the gated term passes through unchanged when no legs touch and goes to zero on contact. Then I'll split the hover term into its absolute-horizontal part and the rest, and handle each separately.

Now I'm wiring the contact gate through a second layer: the contact unit saturates to about one whenever a leg touches, and the gated terms get a large negative offset so they flip to a fixed value on contact.

Still working out the contact gate: the contact unit is sharpened so it reads as clearly off or on, and the gated term then drops by a fixed amount when a leg touches.

Still working out the contact gate, so the angle term and the absolute-horizontal hover part get switched off when a leg touches, with the vertical-velocity part left ungated.

Still working out the weight layout: I'm thinking about zeroing the unused first-layer units so they drop out of the second layer, which means rewriting the first-layer weights and biases compactly instead of editing every second-layer column.

Still writing the weight matrices, so I'll describe this part as filling in all 64 output-layer rows and the second-layer rows for the units I'm keeping, with zeros everywhere else.

Still working out the layer-1 units for the angle and hover terms, with the angle unit scaled to roughly 0.4 times a tanh of the position and velocity terms.

Still setting up the first-layer units: one for the angle target, one for the angular terms, and one each for height and vertical velocity, all squashed with tanh at small scales so they stay near linear.

Still working out the layer-1 units: I'm setting the linear terms at a scale of 0.1 so their tanh stays nearly linear, and keeping the hover pieces separate so each can be gated on its own.

Still working out the absolute-value staircase: I'm checking that summing pairs of shifted tanh steps across the evenly spaced thresholds adds up to roughly |x| once the sharpness is high enough.

Still working out the absolute-value staircase: I'm checking how the pairs of shifted tanh steps sum near zero, where the smoothing pulls the total slightly off the line.

Now I'm checking the absolute-value staircase at x=0, where the pairs of shifted tanh steps add up to about 0.13 instead of zero, which would push the hover target off center.

Still working out the absolute-value staircase: I'm switching to a finer grid with sharper steps, aiming to shrink the offset at zero, and planning to subtract whatever constant remains so the hover target is centered.

Still working out the absolute-value approximation near zero, where the smooth steps leave a small offset. I'm considering a quadratic-like even unit instead, or simply subtracting the constant, since the hover target only needs to be roughly centered.

Still working out the absolute-value approximation, checking how a softened |x| behaves at x=0.2 with the current staircase steps.

Still working out the absolute-value approximation: the staircase sums to about 0.22 at x=0.2, so after subtracting the offset at zero it lands near 0.09 rather than 0.2.

Checking the staircase at x=0.5 now: the pairs of shifted tanh steps sum to about 0.50, so after subtracting the roughly 0.13 offset at zero it lands near 0.37 instead of 0.5. That leaves the hover target about 0.07 short, or roughly 0.036 in the hover term, which is small enough to accept.

I'm now checking whether a finer grid with ten smooth steps, each at a 0.1 spacing and sharpness 10, would shrink the offset at zero to about 0.065, which leaves only a small hover-target deficit. The layer-1 budget still has room, since about 25 of the 64 units are in use, so the extra bumps fit.

Checking the offset at zero for the finer grid: with ten steps at spacing 0.1 and sharpness 10, the constant term works out to about 0.065, so the hover target will need that subtracted.

Still checking the absolute-value approximation: the ten bumps with a constant offset come to about |x| minus 0.065 for large inputs, and at x=1 the last bump only contributes part of its full weight.

Still working out the layer-2 scaling: I'm setting the gate so the angle term is multiplied by the contact suppression, with the angle target built from the two first-layer units.

Still working out the contact term: with no leg touching, the offset it adds to the angle target comes to roughly -0.0045, which is small enough to ignore.

Still writing the gating units as weights...

Still working out the layer-2 gate: I'm checking whether a small scale on the hover term keeps the weights readable, and whether the tiny coefficient on each absolute-value bump stays precise enough.

Still writing the layer-2 weights for the hover gate and the vertical-velocity unit...

Still working out the output logits: the angle terms come from the two gated units, and the hover term gets its own offset.

Still working out the output logits: the angle term comes from the gated unit and the contact unit, and the hover term from the hover gate plus its offset.

Still writing the output weights...

Checking the contact and no-contact cases: with no leg touching, the gate output stays at its resting value, so the angle and hover terms come out as intended. Under contact at rest, the zero output wins over the small negative logits. The flight case only needs the leg units to sit at their off values, which they do.

Still checking the soft clip: tanh scaling of 0.4 gives about 0.185 at u=0.2 where a hard clip would give 0.2, so I'm looking at whether a different scaling or a two-unit clip lands closer.

Still checking the soft clip and whether the heuristic holds up; the main worry is the sign of the angle target, though I'm copying the heuristic as written, so it should match.

Checking whether the bounce case could push the hover target past the threshold when |x| gets larger, since the y term may sit slightly negative at rest.

Still writing the first-layer units as weights...

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the second-layer weights, deciding whether to set the gated units' rows one entry at a time or as full rows of 64 numbers.

Still writing the layer-2 weights for the three gated columns...

Still writing the second-layer weights for the gated columns...

Still writing the output-layer weights for the gated units...

Still writing the output-layer weights for the gated units...

Still writing the second-layer weights, checking the gate columns against the contact and no-contact cases.

Checking the starting state at t=0: the angle target clips to about 0.36, which puts the angle todo near 0.31, while the hover todo comes out negative at about -0.43, so the left orientation engine wins and the lander tilts to counter its sideways speed, as the heuristic would.

Now I'm looking at why the original network hovers instead of descending: its main engine fires most of the time, keeping vertical speed slightly positive, and the largest bias pushes toward that engine.

Now I'm setting the first-layer weights for the angle, hover, and leg-contact units, plus the staircase of tanh steps for |x|, and writing them out as full rows.

Still writing the first-layer weight rows, filling in the zeros around the nonzero entries.

Still writing the first-layer weight rows, filling in the zeros around the nonzero entries.

Still writing the first-layer weight rows...

Still writing the second-layer weights, one element at a time.

Still writing the second-layer weights, filling in the scaled absolute-value terms for the hover target.

Now I'm writing out the second-layer weights for the scaled absolute-value units.

