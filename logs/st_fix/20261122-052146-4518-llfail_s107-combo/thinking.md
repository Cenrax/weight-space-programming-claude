The lander keeps hovering near y≈0.6 and fires the main engine about 58% of the time, so the policy never actually descends. I'm considering replacing the network with a hand-designed controller based on the gymnasium heuristic, reusing hidden units to approximate its linear-style logic, and I'm starting to work out the angle target term.

Still working out the heuristic controller...

I'm setting the logits so that the main engine wins when hover_todo beats the absolute angle term and clears 0.05, with the side engines tied to the sign of angle_todo and the do-nothing action as a constant baseline. That argmax should reproduce the heuristic almost exactly, with only a small mismatch on the side-engine edge case when hover_todo is above |angle_todo| but below 0.05.

I'm treating the heuristic as nearly linear in angle_todo and hover_todo, with the clipping, the |x| term, and the leg-contact case as the only non-linear pieces. To keep the tanh units in their linear range, I'm scaling the first layer's inputs down by about 0.1, which should keep the error tiny.

Next I'm working out how to approximate the clip on the angle target, using a scaled tanh in the first layer so the clipping comes for free.

Still sorting out how to approximate the absolute value in the hover target, since tanh units can't produce |x| directly.

I'm checking whether the |x| term in the hover target matters for this, since tanh units can't produce absolute value directly. Its job is to keep the lander higher when it's far from center, and the success condition needs |x| ≤ 0.2, so dropping it could leave it landing off the pad.

I'm checking whether the |x| term matters here: without it the lander would just descend toward y=0 and rely on the horizontal correction to recenter, and I'm considering approximating |x| with an even combination of tanh units in the first layer.

I'm testing a smooth even function of x, built from two shifted tanh units, as a stand-in for |x|. It's flat at zero near the center and levels off at a plateau for large |x|, so it could roughly replace the absolute value in the hover target.

Checking whether a tanh pair can stand in for |x| here: the difference of shifted tanh units is roughly a quadratic near zero that then levels off, so I'm looking at tanh² of a scaled x as the even approximation and testing how close it gets to 0.55|x| at x=0.2.

Checking whether the tanh pair with a small offset c works as a smooth stand-in for |x|: dividing the difference by 2c should give something close to tanh² of a scaled x, so I'm testing how well that matches 0.55|x| near the center.

Now I'm considering whether the |x| term in the hover target is worth approximating at all. The heuristic works with it, and the approximation should be cheap, so I'll leave it in. The leg-contact case is next: when a leg touches, the angle target drops to zero and the hover target falls to -0.5·vy, so I need to suppress the side engines and fire the main engine only when the lander is falling fast.

I'm considering whether to handle leg contact at all, since right before touchdown the hover target already drives the vertical speed toward zero near the ground. The open question is whether the 0.55|x| term pushing the target upward at y=0 causes any trouble once a leg is touching.

I'm adding a hidden unit that responds to leg contact so the controller defaults to doing nothing once a leg touches, and I'm checking that the lander should settle and fall asleep from there.

Now I'm laying out the layer-1 units, repurposing the first few and zeroing out the rest of the weight columns so they don't interfere.

Still laying out the weights for the hidden layers, specifically zeroing out the unused connections so the controller isn't affected by leftover values.

Still laying out the weights: I'm zeroing the first-layer rows and biases so the unused hidden units output exactly zero, then filling in the second-layer rows only for the units I need.

Next I'm zeroing out the first-layer weights and biases, so the unused hidden units output exactly zero. Then I'm clearing the second-layer biases too, so the unused units in that layer are zero as well and their output weights don't add any constant offset.

Now I'm setting the first-layer tanh units so the angle target comes out of a scaled tanh, and I'm working through the coefficients for that unit.

I'm setting up the first-layer tanh units as scaled linear combinations of angle, angular velocity, height and vertical speed, so each one stays in its near-linear range. The angle target comes from one unit, and a second unit combines angle with angular velocity into the side-engine signal, scaled by 10.

Checking the tanh pair again: subtracting the two shifted units and adding back 2·tanh(c) should give an even function that is zero at the origin and levels off at large |x|, so I'm working out k and c to match 0.275|x| over the range that matters.

Checking the tanh pair with c = 0.5 and k = 2: the difference plus the offset gives roughly 0.03 at x = 0.1, 0.11 at x = 0.2, and 0.22 at x = 0.3, so I'm comparing those values against 0.55|x| to see how close the match is.

Checking the tanh pair at a few more points: with c = 0.5 and k = 2, the even function lands near 0.55|x| at small |x|, so I'm settling on roughly 0.6 times it as the hover term. Next I'm working out how that term combines with the 0.5 weighting.

Writing the second layer now: I'm setting the first second-layer unit to a tanh of 0.2 times the angle target terms, with the hover side to follow.

Now I'm picking the tanh scale for the second layer, with the first unit tracking the angle target and the second tracking hover, both kept small enough to stay in their near-linear range.

Since the logits keep the same order under the shared tanh scale, I can just set the output biases and weights directly. I'm also starting to add a leg-contact unit.

I'm working out how the leg-contact unit feeds into the output logits, and I'm weighing whether a separate unit is cleaner than folding the contact signal into the existing hover and angle units. I'm also considering whether, once a leg touches while still falling, the main engine should fire, which would make the contact case push the hover logit down in proportion to the vertical speed.

I'm checking whether the leg-contact case can be handled without a gate: if the normal hover term stays near zero on the pad, keeping the regular controller running might be fine, but at x≈0.2 the hover term comes close to the 0.05 threshold, so it could keep the main engine firing on the ground.

I'm deciding to have the leg-contact case simply do nothing, since a bonus on the main-engine logit can't separate the falling-on-contact case cleanly. A single leg touching on a tilted lander also falls under that same do-nothing behavior, matching the heuristic.

Now I'm checking the landing speed the heuristic implies: setting the hover term to zero gives a descent of roughly 0.75 m/s at touchdown, which looks like a normal landing rate.

Still working through the sign conventions for the angle target, checking whether the heuristic's positive angle and the left-engine firing line up with how the lander is tilting.

Still writing the heuristic's branch logic...

Still checking how my logit ordering differs from the heuristic's branch conditions, especially the case where the hover target ties with the angle term.

I'm checking that the heuristic's branch logic maps onto my logit ordering: the hover term wins when it beats the angle magnitude and the 0.05 threshold, and otherwise the angle sign decides. The edge cases where the hover term is below the threshold come out as no-op, and the tie cases are the only places the two can differ. Next I'm turning to how faithfully the second tanh layer reproduces these comparisons.

Writing the first-layer weights now, with the position and velocity inputs feeding the first unit.

Still writing out the second-layer weights for the hover unit...

Still writing the second-layer weights, with the hover unit fed by the tanh units and a constant offset of about 0.055.

Still setting the output weights for the controller's logits, with the side and main engine rows picking out the right terms.

Still working through the weights: the first layer's tanh thresholds land where I want them, and the approximation error on the linearized unit stays under about 0.2% in the range that matters.

Now I'm checking the heuristic's descent behaviour and the landing speed it implies, and looking at the diagnosis of why the original network hovers.

Now I'm checking why the network hovers rather than descends: the altitude weights are tiny compared with the vertical-speed weights, so the main-engine decision tracks vy and barely responds to height, which settles the lander near zero vertical speed.

Working out the first-layer weights now, with the position and velocity inputs feeding the first unit and the rest of the rows zeroed out.

Still writing out the first-layer weight rows, filling in the non-zero entries and padding the rest with zeros.

Still writing out the second-layer weights and the output biases...

Still filling in the weight rows, zeroing out the remaining entries.

