The lander keeps hovering around y≈1.1–1.4 and never descends, firing the main engine about 58% of the time. Rather than keep debugging the network, I'm considering swapping in a known heuristic controller, starting from the gymnasium-style angle target based on the state's horizontal position and angular velocity.

Still working through the heuristic's angle and hover targets...

Working out the logits now: the heuristic's decisions map onto linear functions of the two quantities A and H, so the four outputs can be set to L2 = H, L1 = A, L3 = -A, and L0 = 0.05. The argmax over those should reproduce the heuristic's choices exactly, so the network's output layer only needs to be linear in A and H.

Now I'm checking whether the leg-contact branch matters: once the lander touches down, the heuristic zeroes the angle term and switches the hover term to a velocity damping, but if the non-contact formula keeps running after touchdown, the hover target would sit near 0.275 times the horizontal distance.

I'm checking whether the abs() on the horizontal position in the hover target can be approximated with tanh units, since a plain tanh can't produce |x| directly. I'm also weighing whether the leg-contact switch needs to be built in, since on the ground the non-contact formula gives a small hover target and the angle term stays near zero.

I'm trying to approximate |x| with tanh units, since a plain tanh can't produce an absolute value directly. A symmetric pair like tanh(a+bx) + tanh(a-bx) only gives a quadratic near zero, so I'm considering whether a second layer with higher gain could make an abs-like shape instead.

I'm weighing a simpler route for the |x| term: either drop it, or replace it with a quadratic, since the horizontal position usually stays within about ±0.5. I'm also wondering whether a saturated tanh unit in the first layer could supply the sign of x that an absolute value needs.

I'm still working on the |x| term, considering whether a sum of shifted tanh units could approximate the absolute value piecewise across the expected range of horizontal positions.

I'm still weighing how to approximate the absolute value in the hover target, since tanh units can't produce |x| directly. I'm considering whether a sum of shifted tanh units could build a piecewise ramp shape across the expected range of horizontal positions.

I'm trying to approximate |x| from tanh units. A pair of tanh units with opposite inputs gives only a quadratic near zero, so I'm weighing a quadratic or a sum of shifted steps instead.

Still weighing how to keep the hover target's |x| term, or whether to drop it and let the descent ignore horizontal position, since the lander starts near center and the angle term already pushes it back.

Working out how the lander's descent time scales with the hover target: the velocity-to-height conversion gives a roughly 0.9-second time constant, so descent would be quick. I'd still keep the horizontal term in the hover target so the lander stays high while it's far off-center, since the heuristic's landing success depends on that.

Now I'm looking at how to clip the angle target softly, so a tanh unit can keep the tilt request within about ±0.4 radians.

I'm now laying out the first layer so that the angle and angular-velocity terms stay in tanh's near-linear range, which lets the second layer combine them into the A signal cleanly.

Now I'm laying out the weight edits: I'll set the unused units to zero so they contribute nothing, and only adjust the few units the heuristic needs, editing those columns individually rather than rewriting every row.

Now I'm zeroing the weights for the unused first-layer units, so they output zero and their downstream connections stop mattering. Then I'll set the remaining second-layer units and clear the third-layer rows I don't need.

Still laying out the weight edits: the unused first-layer units get zero weights so they output nothing, and the second layer only needs the few units that carry the heuristic's signal.

I'm considering how the leg-contact state should change the controller: one option is a bonus on the do-nothing logit when either leg touches, which would stop the side engines from firing after touchdown, but if the lander is still falling fast it might not slow down enough before crashing.

I'm checking what the lander's height reads when its legs are resting on the ground, since the heuristic's hover target depends on whether the y observation sits near zero at touchdown.

I'm checking what the lander's angle and horizontal term would do while it sits on the ground: with x near 0.1 and little horizontal velocity, the tilt target stays small, so any real tilt of a few hundredths of a radian would push the side engines to fire.

Next I'm adding a contact bias to the do-nothing logit, so the side engines stay quiet once both legs touch. Fast falls would still trigger the main engine, and when the lander is settled the controller should simply hold still.

I'm now approximating the absolute value of the horizontal position with a set of shifted step-like units, and I'll sum those linearly in the second layer.

I'm now approximating the |x| term with a set of shifted step-like units, mirrored for negative x, and summing them linearly in the second layer, since the exact shape matters less than the hover target rising with horizontal offset.

I'm approximating the absolute value with a bump built from the difference of two shifted tanh units, which gives a quadratic shape near zero and flattens out at larger horizontal offsets.

I'm checking the scaling of a tanh-difference bump against the target 0.55|x|, comparing the shape at several horizontal offsets to find a workable scale factor.

Still weighing how to keep the |x| term in the hover target, and checking the scale: two shifted tanh units with opposite signs give a bump that rises from zero at center toward a plateau, roughly matching 0.55|x| when scaled by about 0.3.

Still writing out the linear terms for the main-engine and side-engine logits...

Still setting up the first-layer units: one for the clipped angle target, and two tanh units around x = ±0.3 for the horizontal hover term. The remaining units will carry the angle and vertical velocity signals.

Now I'm keeping the linear parts of the angle and height terms inside tanh's near-linear range, using a small gain of 0.3, so the remaining error stays around 4% and doesn't change which engine fires.

Now I'm setting the second-layer units for the final A and H signals, and I'm accepting that the two stages compress the signal a little, which is fine here.

Setting the logits straight from the tanh outputs, with the same scale factor on both sides, keeps the comparison between H and |A| intact.

Still settling the first-layer weights: I'll use a small gain of 0.2 so the linear angle and angular-velocity terms stay in tanh's near-linear range, and set the first-layer weight on the angle to about -0.1 with -0.2 on the angular velocity.

Now I'm setting the weights for the second layer: the A signal gets a small gain on the clipped angle target and a larger one on the angle-and-velocity term, while the H signal combines the hover bump with the vertical terms.

Writing the output-layer weights: the main-engine logit and the side-engine logits are set from the scaled hover and angle signals, and I'm setting the leg-contact bias so it sits around 10 in logit units.

I'm checking whether the leg-contact bias can be large enough to keep the main engine quiet once both legs touch, while still letting a fast fall trigger it. Since the hover target pushes vertical velocity toward zero near the ground, the lander should already be descending slowly by touchdown, so the bias only needs to win against small residual vertical speed.

Still deciding how strong the contact bias should be. A bias around 0.5 would let the lander fire the main engine on touchdown only when it is really falling fast, and side engines only when the tilt term is large. I'm wondering whether that could keep firing persistently after a tilted landing, which would stop the lander from settling.

Checking the y-value at rest: I'm assuming it's close to zero, maybe slightly negative, which would keep the hover term from firing the main engine on a settled lander. The tilt term stays near zero on a flat pad, so the side engines should stay quiet too. I also want to keep the hover-at-altitude case from the original network in mind as a possible failure mode.

Still checking how the heuristic's angle target is computed, and I'm comparing the sign conventions against the controller I wrote so the side engines fire in the right direction.

Still writing the heuristic's decision branch, checking the leg-contact override and comparing the hover signal against the angle signal to choose which engine fires.

I'm settling on the contact bias: making it around 1.0 would push the threshold for the main engine up, so it only fires on a hard touchdown.

Now I'm checking the contact threshold: a leg-contact term around 0.5 should keep the main engine quiet on touchdown unless the fall is fast. Then I'm verifying the horizontal-hover term against the main-engine signal F.

Checking the remaining terms: the main-engine hover signal works out to 0.15 times the horizontal hover bump, minus the vertical terms, and the threshold for firing it comes out to about 0.05.

Still zeroing out the remaining first-layer units and clearing the other output rows so the network only carries the heuristic's signals.

Now I'm replacing the second-layer weight rows so only the three columns I use carry nonzero weights, and I'm setting the remaining biases to zero.

Still writing out the first-layer weights, setting the position, velocity, and angle inputs into their tanh units.

Still writing out the weight matrices for the network: the first-layer rows for position, velocity, and angle, then the second-layer rows that carry the heuristic signals.

Checking the contact case now: with the leg-contact logit near 0.5, the main engine only wins once the fall is fast enough to push the hover signal past the threshold, so the network stays quiet on a soft touchdown.

Now I'm writing out the weight rows for the network, which means filling in 72 numbers per row, and I'm keeping track of which columns carry nonzero values.

Writing out the first-layer weight rows now, filling in the values for the position, velocity, and angle inputs.

Still filling in the first-layer weight rows, zeroing everything except the inputs I use.

Still writing out the zero-padded weight rows for the network, filling in the 72 values per row.

