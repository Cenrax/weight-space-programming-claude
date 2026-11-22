The policy is hovering: it fires the main engine too often, drifts right toward x≈0.8, and keeps climbing to y≈1.74 without ever descending. I'm going to swap the learned network for a hand-designed controller that this architecture can express, reusing hidden units to mimic the gym heuristic. I'm starting to sketch its angle target from the state.

Still working out the controller logic: the gym heuristic's angle and hover targets have to come out as linear terms the tanh units can carry, with the argmax picking between the thresholds.

Still working out how to carry the linear terms through the tanh units, with small scaling so they act like linear maps and the final output gets rescaled to recover the right magnitudes.

I'm checking whether the comparisons still hold once the tanh layers saturate, since the threshold decisions depend on the hover term against the absolute angle term. Keeping the input ranges small should keep both near-linear where they matter, though large magnitudes may distort the comparison.

Checking the scaling: with a small input factor, the tanh layers stay nearly linear, so the output should track the original quantity. The remaining question is whether a compression applied equally to both sides keeps the hover-versus-angle comparison intact.

Still working out how to get the absolute-value term for the hover target. A plain linear combination of tanh units can't produce |x|, so I'm looking at whether a saturating unit applied to x can stand in for it, or whether dropping that term would cost too much in landing accuracy.

I'm trying to get |x| out of tanh units, which they can't produce directly. One idea is a bowl shape built from the difference of two shifted tanh curves, which is even and roughly quadratic near zero.

I'm checking the bump values at a few points: at x=-1 it's about 1.52, at x=0.5 about 0.96, and at x=1 about 0.23. Scaling that bump into a rough |x| curve gives roughly 0.43 at 0.5 and 1.0 at 1, but it undershoots near zero, around 0.08 at x=0.2 against the true 0.2. That's a quadratic-like shape near the origin, which may be acceptable since the hover target is small near the pad anyway.

Now I'm checking whether the angle target needs clipping, since large velocity terms could push the tilt too far. A tanh unit on the combined target should clip it smoothly, so I'm going to write that clipping as one hidden unit.

Now I'm working out the angle target: the clipped tanh term contributes 0.2·h, and the angle and angular velocity terms are near-linear, so I'll check whether a small scaling keeps the whole layer in its linear regime.

Setting the first-layer scaling to 0.3 keeps the tanh units in their linear range, so the term passes through nearly unchanged. The second layer then gets a weight of about 3.33 on each side to recover the logit magnitudes for the left and right options. Turning to the hover target, it comes out to 0.275 times |x| minus 0.5 times y, with the velocity part already zero.

Now I'm working out how the hover term's absolute-value piece fits into the second layer: the two shifted tanh units give a bowl that approximates |x|, which gets scaled by 0.275 and combined with the layer-1 unit for the height and velocity terms.

Trying a different bump width now, d=0.3 with k=3, and checking how closely its values track |x| on the range near zero.

Trying d=0.6 with k=1.5 to see whether the bump stays closer to linear over the range, starting from the value at x=0.

I'm checking the quadratic-like shape of this bump against |x| at a few points, and I'm weighing whether to scale it to match at x=0.5 so the hover term still pulls the lander sideways when it's far from center.

Checking whether the hover term is needed at all: I'm weighing if the lander can just descend while correcting sideways, since the angle target already includes a position term that pulls it back toward center.

Working out how fast the lander's height and horizontal position actually change per second, since the vertical observation drops about 1.1 times its velocity each second while horizontal moves at about half its velocity.

I'm deciding whether the leg-contact case needs special handling, since the heuristic sets the angle target to zero and the hover target to just the vertical velocity term. Suppressing the main engine once the legs touch would mean a large bias toward action 0, and since the lander should just settle after landing, that seems workable.

Working through a quick idea for the leg-contact case: once a leg touches, I'd add a bias toward the no-op action through a simple pass-through hidden unit, so the lander settles rather than firing again.

Checking the leg-contact case: if the main engine fires on touchdown when the vertical speed is strongly negative, the landing speed is already being controlled before contact, so after touching down I'd rather let the lander settle. The open concern is whether a leg bouncing back off the ground flips the decision again.

Weighing whether the main engine should stay quiet once a leg touches. A modest bias toward doing nothing seems safer than a strong one, since a very fast descent could still justify firing.

Still working out the leg-contact override: once both legs settle, the do-nothing bias lets the lander fall asleep, but an off-pad touchdown would fail regardless. I'm now deciding how to set the output biases, either keeping a small baseline on the no-op logit or zeroing all of the third layer and setting only the units I've designed.

Still working through the weight matrix: rather than editing each column entry by entry, I'm weighing whether to zero the whole second-layer matrix, which would mean writing out all 72 rows.

Writing weight matrices...

Writing the hidden-layer weights for the remaining units now: a clipping unit, two terms for the angle and hover targets, two bump units for the |x| shape, and a leg-contact unit.

Now I'm checking the range of the height-term argument, which stays near -0.35 at most, so the compression from tanh is only about 4% and acceptable. Then I'm confirming the clip unit's slope at zero matches the original clip, and I'm turning to the absolute-value approximation, where the bump difference is what needs to land on the right scale.

Next I'm checking the bump's scale at a few points: matching at x=0.5 gives a factor near 0.775, which overshoots toward the edges but undershoots close to center.

Now I'm combining the hover term into one expression: half the scaled target, minus the height and vertical velocity parts, which reduces to the bump difference plus the leg-free layer-1 unit. I'm setting the second-layer unit's input to a small multiple of that combined value.

Writing layer-2 weights...

Finalizing the weight layout for the leg-contact unit and the output layer.

Next I'm weighing whether a do-nothing bias after the first leg touches could cause a crash, since the heuristic's own behavior in that case is what I'm checking against.

Checking whether the leg-contact case holds up: the touchdown speed works out to roughly -1 m/s, which seems gentle enough. I'm also wondering whether the lander's height is measured from the legs at touchdown, so that y≈0 really means contact.

Checking the hover dynamics next: the heuristic with these gains reportedly scores around 200 or more, so the |x| bump approximation and the slight tanh compression should stay close to it. I'm also confirming that the angle convention matches, with angle_todo above 0.05 selecting the left engine. At the initial state (x≈0, y=1.4, vy=-0.5) the hover target comes out negative, so the main engine stays off and the lander falls, as the heuristic does.

Still filling in the weight matrices, this time the remaining layer-1 rows for the clip and hover units.

Still writing out the weight entries, now the first layer-2 unit's input weights and the layer-3 rows that pass it through.

Writing the second-layer weights for the angle term and the leg-contact unit now...

I'm noting that the current policy keeps firing the main engine on about 58% of steps even when the lander is high and already moving upward, so it climbs and drifts instead of coming down. I'll check the trace for that pattern, though I can't confirm the exact numbers from here.

