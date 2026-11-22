I'm working out a policy by adjusting the network's weights, and the simplest robust route seems to be a hand-built heuristic controller. The known gymnasium heuristic computes target angle from the state, then derives angle and hover corrections from it.

Still writing the decision logic...

I'm checking whether the clipping and the absolute value can be approximated with tanh units, so the whole decision stays linear in the two quantities.

I'm trying to get abs(x) out of tanh units, since tanh by itself is odd and can't produce an even function directly. One option is to sum two shifted tanh terms, tanh(a*x - b) + tanh(-a*x - b), which is even in x, though it only roughly tracks |x| and needs the offset tuned.

Now I'm working out how to get the even function out of tanh units, since the heuristic's tanh-shaped approximation of |x| is not quite exact and the scale has to be chosen.

Still working out the layer-one features: I'm using a tanh unit scaled so it roughly clips the target angle, and a near-linear unit for the current angle.

I'm setting up the remaining layer-one units: a few near-linear tanh features for angular velocity, height, and vertical speed, plus a pair of shifted tanh terms to approximate the absolute value. I'm also figuring out how to gate the leg-contact case so it overrides the normal control.

Now I'm weighing how to handle leg contact: either a flat override toward doing nothing, or a large bias on the main-engine logit so it still fires when the lander is falling fast.

Now I'm thinking through the leg-contact case: adding a large bias to the main-engine logit so the lander simply does nothing once its legs touch, which should also let the body come to rest.

Now I'm working out the target angle as a scaled, clipped function of the horizontal offset and velocity, with the angle and angular velocity terms subtracted from it.

Checking the sign convention once more: positive x and positive angle target push the thrust toward the left, which matches the heuristic, so I'll trust that part and move on to the hover term, H = 0.55|x| - y.

Still writing out the layer-two units: one for the main-engine decision, one for the side-engine decision, and one for leg contact.

I'm checking that the same scaling δ on both the A and H pre-activations keeps their order intact through tanh, since tanh is monotone and odd, so the 0.05 threshold and the sign flip on -A still hold.

I'm now looking at how much the small-input tanh approximation drifts at the larger values, roughly a 1% error at a z of 2, which seems acceptable. Next I need to zero out the unused output weights and layer-two contributions so only the units I'm building affect the logits.

I'm planning to zero out the unused layer-one units by setting every first-layer weight row and bias to zero, so they output nothing into the second layer and I don't have to edit each column one by one.

Now I'm setting the remaining weights to zero, so the unused layer-one units output nothing into layer two, and then I'll clear the matching output rows.

Still writing out the first-layer units: one for the clipped target angle, a few near-linear ones for the current angle, angular velocity, height, and vertical speed, all scaled down so tanh stays close to linear.

Still working out the abs-value approximation from tanh units, checking how the slope near zero depends on the shift and scale.

Checking the tanh approximation of the absolute value at a few sample points to see how close it stays to |x| over the range that matters.

I'm checking the tanh approximation of the absolute value at a few points, comparing the scaled values at x = 0.25, 0.5, 0.75, and 1 to see how far the curve bends away from a straight |x|.

I'm checking how close the tanh-based abs approximation stays to |x| for small shifts, testing a few values of b to see whether a smaller offset gives a more linear rise.

I'm testing b=1 and a=2 for the absolute-value approximation, checking the tanh values at the ends of the range to see how linear it stays over [0, 1].

I'm checking the tanh approximation of the absolute value at a few points, and at x = 0.25, 0.5, 0.75, and 1 it gives roughly 0.16, 0.56, 1.0, and 1.29. Scaling by about 0.8 brings these close to |x|, though the curve is still a bit convex near zero and concave toward the end.

Now I'm turning the absolute-value term into a hover target: scaling the tanh pair by about 0.8 and the 0.55 factor, giving roughly 0.44 times the sum plus a constant offset, then halving it for H.

Now I'm setting the output weights for the two layer-two units: one combining the target-angle term and the angular corrections, and one combining the hover term and the vertical corrections.

Still working out the contact term: I'm wiring the leg sum through a tanh unit and scaling it into a layer-two gate that should fire only when the legs touch.

Now I'm checking the leg-contact gate: a large weight on the contact unit should force the do-nothing action once the legs touch, though I'm not sure the body won't still hit the ground if it's falling fast.

I'm weighing whether the leg-contact case should just zero the logits or also keep the main engine firing when the lander is still sinking fast, since the tilt and descent could still matter after a leg touches.

Still sorting out the gating for the contact case: I'm considering a separate unit that switches on only when the legs touch and the lander is still sinking past a small threshold.

I'm weighing whether to skip the leg-contact gating altogether, since doing nothing on touchdown is close enough to the heuristic. The real concern is a bounce: once a leg lifts off again, normal control resumes, and with vy slightly positive the hover term goes negative, so the engine stays quiet.

Now I'm adding a gated main-engine term for the contact case, so that the lander still fires when it touches down while sinking fast.

Still working out the contact gating: I'm weighing a third layer-two unit that fires only when the legs touch and the lander is still sinking, then boosting the main-engine logit so it overrides the do-nothing default.

Checking the contact gate: the third layer-two unit should push the main engine on when the legs touch and the lander is still sinking, and the offset keeps it at zero in flight. The transition range is the part I still need to pin down.

Still sorting out the contact-case weights: I'm leaving the unused first-layer units at zero, and checking that the leg-contact unit only adds main-engine thrust when the lander is still sinking.

Still writing out the layer-two pre-activations: the first unit takes δ·A, with weights 0.2, -5, and -10 on the first three layer-one units.

Checking the tanh approximation of the first-layer units: the angle term looks fine, and the angular velocity term stays accurate over its range, but the height term starts to drift a little at the top of the range.

Still writing the output weights for the layer-two units, including the gate that turns on the main engine during leg contact.

Now I'm checking the leg-contact gating with the numbers: the main-engine term should switch on only when the legs touch and the lander is still sinking, and stay off in flight.

Still writing the heuristic's angle and hover logic, recalling how it clamps the target angle and scales the hover target.

Still writing the heuristic's override for after leg contact, where the hover term just damps the fall speed.

I'm checking how far the tanh-based angle term drifts from the clipped target, and whether the softer saturation near 0.4 is acceptable given the heuristic it's meant to mimic.

Checking the hover constant: 2·tanh(1) ≈ 1.523, so 0.44·1.523 ≈ 0.670, and halving gives 0.335. Plugging in x = 0, both tanh terms equal −0.7616, which brings the hover target to zero, as expected.

Now I'm writing out the first-layer weights row by row, starting with the x-position row.

Now I'm filling in the rest of the first-layer weights: the y row gets 0.1 on the height unit, vx gets 2.5 on the angle unit, and vy goes onto its own tanh unit. The angle and angular-velocity rows each get a 0.1 coefficient, and both leg rows feed the contact unit at weight 2. The biases on the two saturating units sit at -1.

Still writing the weight matrices: the second-layer rows for the first eight units, with the hover bias and the main-engine offset placed in the right columns.

Still writing out the first-layer weight matrix, row by row.

Still writing out the first-layer weight matrix, row by row.

Now I'm finishing the weight matrices: the second-layer rows for the remaining units, with the hover bias and main-engine offset in place, and then the output weights.

