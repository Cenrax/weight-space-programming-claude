I'm trying to fix a landing policy that hovers instead of descending: it fires its main engine about 577 out of 1000 steps and drifts sideways. A weaker main engine would usually need more firing to hover, but the policy is climbing, which points to over-firing rather than under-firing, and I can't yet square that.

I'm going to replace the network with a hand-written heuristic controller, wiring the hidden units to compute its angle and hover targets, and I'm checking whether it still works with the weaker engine. Working through the main engine's impulse per step, it comes to about 1.39 units, and I'm starting on the lander's mass from its polygon area.

I'm working out the lander's mass from its polygon and legs, which comes to roughly 4.96. With the weaker engine's impulse of about 1.39 per step, that gives a net upward acceleration of around 4 m/s² against gravity's 10, so the heuristic should still be workable at roughly 71% firing duty.

I'm sketching how to implement the heuristic's angle and hover computations in an MLP, using near-linear tanh units for the linear parts and a second layer for the comparisons.

I'm working out how to get the |x| term for the hover target, since a single tanh won't give an even function, so I'm considering pairing two tanh units mirrored around zero.

I'm weighing whether the |x| term in the hover target is worth approximating at all. Two mirrored tanh units could give an even, roughly quadratic shape near zero, but I'm wondering if dropping the horizontal dependence from the hover target would be simpler and still keep the lander high enough to correct its drift.

I'm checking whether the heuristic's hover target can be dropped entirely, since the lander's initial sideways push is the main thing the |x| term would need to handle. Working through the initial impulse from the applied force, I get a sideways velocity that looks larger than the 0.578 shown in the trace, so I'm sorting out where the scaling goes wrong.

I'm checking the heuristic's hover target: with the weaker engine, the descent rate it asks for is set by how far the lander sits above the target height, so starting at y≈1.4 it would want a fairly steep sink rate. I'll have to see whether the |x| approximation and the descent behaviour still line up with the standard-environment heuristic.

I'm converting the vertical speed target into meters: the heuristic wants vy = -Y in observation units, which works out to roughly v ≈ -1.125·Y in m/s, so the descent rate scales with height above the pad. I'm now checking what deceleration that demands against the weaker engine's net upward acceleration.

I'm checking how the lander falls from about 9.3 m with near-zero vertical speed, since the heuristic's target descent curve would need more deceleration than the weaker engine can supply at that height.

I'm settling on a gentler vertical target for the weaker engine, setting the descent to half the height above the target, which works out to a deceleration of about 2.9 m/s² at the starting height. That's within reach of the 4 m/s² net upward acceleration, so the controller should be able to follow it.

I'm checking where the legs actually touch down, since the descent target needs to sit slightly below ground for the lander to settle on the pad instead of hovering above it.

I'm working out where the leg contact sits relative to the lander's center, since the touchdown height determines whether the target descent should go slightly below zero.

I'm checking the descent target with gains of 0.5 on the height and 1.0 on vertical speed, which leaves the lander sinking at roughly 0.375 m/s right at the pad, so it still touches down. I also want the firing condition to compare the hover error against the angle error and a fixed 0.05 threshold.

I'm laying out the policy's decision as a set of four logits: a constant threshold for doing nothing, the hover target for firing the main engine, and the angle target plus its negation for the side engines. Taking the argmax of those logits reproduces the heuristic's branching exactly, so the remaining question is whether the hover and angle targets can be built from near-linear layer activations.

I'm checking whether the hover and angle targets can stay in the near-linear range of tanh, since the policy's argmax only needs their relative ordering. I'm also considering how the leg contact changes the controller once the lander touches down.

I'm checking whether the lander can rest on the ground without firing again, since a resting y below the threshold would make the hover target trigger the main engine and lift it off. The |x| offset on the target could also push it over the threshold after landing, so I'm considering adding a large negative term whenever the legs are in contact.

I'm making sure the policy keeps its engines off once the legs touch, since any firing would wake the body and could lift it off. My plan is to add a large bias to the no-op logit whenever the legs are in contact. I'm still weighing whether a brief single-leg touch during a tilted landing should also cut the engines, as the heuristic does.

I'm estimating where the lander's body rests once it lands, by placing the leg joints and the body's lower edge relative to its center.

I'm working out where the leg ends sit by rotating the leg's local anchor through its angle, since that sets how far below the lander's center the feet reach at rest.

I'm working out the leg center by flipping the sign on the rotated anchor, which puts it slightly above the joint at this angle. I'm still checking how the leg angle changes that offset.

I'm working through the leg angle at rest: the joint gets pushed up to its 0.4 lower limit right away, and I'm computing where the leg's anchor point lands from that rotation.

I'm working out the leg's bottom edge from its rotated box: at the 0.4 limit the leg hangs below the lander's center by about 0.57, and as the motor drives it toward 0.9 on landing, the leg center rises until its lowest point reaches zero.

I'm estimating the lander's resting height from the leg geometry: the body ends up roughly 0.5 m above the ground, which puts the normalized height slightly below zero. With the hover gains, that could push the target just over the firing threshold at some horizontal offsets, so I'll add a leg-contact override to keep the main engine off.

I'm checking whether the side-engine control and horizontal convergence still hold with the weaker main engine, since the heuristic's tilt-and-thrust approach should still work. I'm also weighing whether to keep the vertical-speed gain or drop it, since a slower descent would still fit within the step limit.

I'm checking the descent curve against the engine's limits: the target needs about 2.9 m/s² of deceleration at the starting height, and the weaker engine still has roughly 4 m/s² of net upward acceleration, so there's some margin, though tilting reduces the vertical thrust a bit.

I'm settling on a slightly smaller vertical gain, 0.4 on the height error with the velocity term kept at 1.0, which gives a descent rate of about 0.45 times the height. That should still brake enough near the start, and the side engines taking priority over the main engine during tilts shouldn't cost too much braking. Working through the time to the ground, it comes to roughly 380 steps, which fits inside the limit.

I'm settling the descent gains: about 0.4 on the height error and 1.0 on vertical speed, which keeps the sink rate near the pad gentle. Next I'll set the input scales for the controller.

Next I'm working out how to set the layer-2 weights, since repurposing a unit means editing its incoming weights from every layer-1 unit, which is a lot of individual entries.

I'm weighing two ways to zero out the unused first-layer units: either clearing their first-layer weights and biases (about nine edits each), or zeroing their outgoing weights into the second-layer units I'm repurposing (64 edits per unit), and I'm leaning toward the first.

I'm weighing whether to overwrite the full second-layer weight matrix row by row or to zero out just the entries feeding the units I'm repurposing, since the second option means far fewer edits.

I'm planning to zero out the unused first-layer units by replacing all eight input rows and the bias vector with explicit values, since that makes every unused unit output exactly zero in one go, and then I'd only need to set the few second-layer weights that come from the units I actually use.

I'm zeroing out the unused layer-1 units by replacing the full input weights and bias, so they output nothing. Then I'll overwrite the layer-2 rows for the units I keep and zero the rest, so only the outputs I actually use carry signal.

I'm sketching the first layer as a few explicit units, starting with one that turns the horizontal offset and horizontal speed into a clipped angle target, since the heuristic sets the target tilt from those two values.

Still writing the first-layer units...

I'm working out a smooth even-function stand-in for |x|, using a pair of shifted tanh units so the output depends on horizontal offset alone.

I'm working out a smooth even-function stand-in for |x| from a pair of shifted tanh units, and I'm trying a scale of 3 with an offset of 1 to see how closely it tracks the absolute value over the small range of horizontal offsets.

Checking the tanh-based approximation of |x| at a few sample points, the values rise monotonically with distance from zero, so it works as a stand-in even if it isn't exactly linear.

I'm checking whether the constant from the tanh pair can go into the layer-3 bias instead of layer 2, so the small-signal layer stays clean.

Still writing the layer-2 units...

Still working out the tanh approximation for the angle error and the angular velocity term...

Still working out the second-layer unit that estimates the hover target from the height and vertical speed...

Working out the hover target from the normalized height: the target is 0.16 times the |x|-approximation term, minus 0.4 times the height, minus the vertical speed, and I'm turning the height into the layer-1 tanh unit's value to plug in.

Still working out the hover target's coefficients from the scaled layer-1 outputs...

Still working out the output-layer weights: the threshold check of 0.05 is going into the bias, and the leg-contact signal gets a large weight so it dominates logit 0.

Checking the heuristic's sign convention against the weaker-engine setup: positive angle_todo should map to the left engine, which matches the gymnasium heuristic, so the side-engine logic should carry over.

Still writing the heuristic's angle and hover checks...

Still working out the hover check: the heuristic scales the vertical-speed term at 0.5, so to compare fairly against the angle term I need to keep that same scale rather than my 0.4/1.0 gains.

I'm checking whether the hover threshold should be scaled by the same 0.5 factor as the heuristic, so it compares fairly against the angle term. That puts the main engine's trigger near a descent rate of about 0.75 to 1 m/s near the pad, which looks gentle enough, and I'm wondering whether the weaker engine's overshoot once it crosses that threshold will push the landing too hard.

Still working out the hover check, now converting the scaled heuristic form into explicit coefficients on the layer-1 outputs.

Now I'm setting the hover check's weights on the layer-1 outputs, with the same tanh scaling as the angle check so the two stay directly comparable.

Checking the tanh mapping on the logits: since v0 and v1 use the same tanh scaling as the threshold, the comparisons should hold, so I'm setting the output weights to 10 on the angle and hover signals and 30 on the leg-contact signal, with a bias of 0.5 on logit 0.

Still working out the linearization error on the angle term: tanh(0.5 × 0.4) comes out about 1.3% low, which I'm checking against the side-engine threshold.

Still writing the first-layer weights...

Still writing the first-layer weights...

Still writing the second-layer weights...

Still writing the second-layer weights...

Still working out the first-layer weights...

Still working out how the weaker engine's thrust changes the horizontal braking, and whether the hover trigger only fires once the lander is near its target tilt.

I'm checking the hover descent speed against the engine's capacity: the target descent at the top is about 4.95 m/s, and while the deceleration needed to follow it looks manageable, the main engine would have to fire roughly half the time to keep up. I don't think the lander can get stuck hovering, since the target always stays descending.

Estimating the descent time now: the lander should take roughly 200 steps to bring its height down to near the ground once it tracks the target.

Checking the descent speed against the earlier estimate, I'm rederiving the vertical velocity relation: the required deceleration works out to about 1.35y + 0.34 m/s², or roughly 2.2 m/s² at the starting height, which the main engine can handle.

I'm checking whether the weaker engine's torque from its offset matters, and it looks minor. The legs-contact cutoff at 10·v1 > 0.5 matches the tanh threshold of about 0.05, and the leg signal's weight of 30 dominates the other logits. Something doesn't add up yet: the hover duty is about 71%, but the engine fires only about 58% of the time, and the lander still climbs slightly, so the over-firing explanation needs another look.

Let me check the mass figure: a 4.82 kg body gives about 14.4 m/s² from the main engine, so firing 58% of the time can't offset gravity, and the climb still doesn't add up.

Still checking the lander's mass: the polygon's shoelace area should give the body mass, and if that's right, the main engine's thrust can't offset gravity at 58% duty, so the climb still doesn't add up.

Checking the lander's area again: the shoelace sum comes to 1734, so the body is about 867 square units, and the mass is roughly 4.82 kg. The hover duty depends on which gravity figure applies, which is the part I still need to pin down.

I'm checking the side-engine impulse, which is mostly horizontal and too small to change the vertical balance. The numbers still don't explain why the policy climbs, so I'm considering whether the trace came from the standard environment or whether my mass and thrust estimates are off.

Now I'm working out why the network's vertical channel keeps the main engine firing, and I'm checking which weights push the lander to climb instead of descend.

Now I'm filling in the first-layer weight matrix row by row, with the main features weighted and the rest left at zero.

Still writing the first-layer weight rows...

Still writing the second-layer weights...

Still working out the second-layer weights for the hover branch, keeping the tanh scaling consistent so the comparisons still hold.

