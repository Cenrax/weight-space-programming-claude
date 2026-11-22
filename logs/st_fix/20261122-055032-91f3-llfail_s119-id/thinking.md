I'm going to skip training and hand-code a controller instead, using the standard LunarLander heuristic. It sets a target angle from the lander's angle and horizontal velocity, clamped to a small range.

I'm working out how to turn the gymnasium heuristic into a tanh MLP. The plan is to approximate the linear terms in the near-linear regime of tanh and use a pair of units to capture the absolute value of the horizontal position.

I'm weighing whether to approximate the absolute value of x with a pair of tanh units, since a plain tanh sum only gives an odd or quadratic-like term. Ignoring the |x| contribution or approximating it as a quadratic are the two options I'm considering, given that |x| stays mostly under about 0.5.

I'm weighing how to get the lateral-distance term into the network: the hover target needs |x|, and a single tanh can't produce that, so I'm considering whether a quadratic stand-in is acceptable. For the decision itself, I'm thinking of logits where the hover score is compared against the absolute angle term with a 0.05 floor.

Now I'm laying out the four logits as linear functions of the two heuristic terms: a constant 0.05 for action 0, angle_todo for action 1, negated angle_todo for action 3, and hover_todo for action 2. Taking the argmax over these reproduces the heuristic's choice, since the larger of the two angle logits is |angle| and the hover logit is compared against it. The remaining work is getting these terms out of the two tanh layers, which is where the clipping, the |x| term and the leg override come in.

I'm checking the tanh scaling for the angle and hover terms: with a small gain the features stay near-linear, and the roughly 1% error only matters near decision boundaries. Now I'm turning to how to build the |x| term with two units in the first layer.

I'm still working through how to get the |x| term out of the tanh units. One idea is a tanh-based approximation of the absolute value; another is a quadratic stand-in for it.

I'm testing whether a symmetric pair of tanh units can produce an even, |x|-like shape: their sum's curvature is positive near zero and it flattens out at the far end.

I'm testing whether a symmetric pair of tanh units with a nonzero offset can give a usable even shape for the hover term, since the offset's curvature is what makes it even. Then I'm considering whether a simple even function of x could stand in for the 0.55|x| target, given that the hover term only matters modestly.

I'm checking whether the |x| term is needed at all, since the lander starts near the center and the angle target already pulls it back toward the pad.

I'm considering a different route for |x|: a staircase of shifted saturating tanh units could approximate the absolute value, though it would need several units.

I'm sketching a staircase of shifted tanh units to approximate |x|, with steps spaced every 0.1 and the error scaled down by the hover coefficient. Then I'm checking how the 0.275 factor and the 0.5 scaling of the hover term affect the overall magnitude.

I'm building the |x| term from a staircase of shifted tanh units, with steps every 0.1 from 0.1 to 0.8 on each side, so that the summed steps approximate the 0.275|x| needed for the hover target.

Now I'm checking the offsets for the staircase steps, starting with the first unit at x=0 and confirming its small contribution.

I'm settling on a staircase of shifted tanh units for |x|, with 8 steps per side. That gives about 16 units and covers |x| up to 0.8, and the small offset at zero can be subtracted out.

I'm settling the clipping for the angle target: rather than a hard clamp at ±0.4, I'll use a soft clip of the form 0.4·tanh((0.5x + vx)/0.4), which stays close to linear for small values.

I'm checking the sign convention: a positive angle target tilts the lander so the main engine thrust points left, back toward the pad, which is the correct direction.

I'm adding a leg-contact override, since once the lander touches down the angle target should drop to zero and the hover target should depend only on vertical velocity. I'm considering a big constant shift to turn off the side engines on contact, since a gate can't be built from tanh units directly.

I'm checking whether the lander's height at rest is close enough to zero that the hover term would keep firing the main engine after touchdown. A small leftover offset from the smoothed |x| could tip it over the 0.05 threshold.

I'm checking that the lander won't keep firing its engines once it's down: any engine firing wakes the body, so after a leg contact the controller should favor doing nothing, with the main engine only if it is still falling fast.

I'm settling the leg-contact gate as a tanh unit that goes to -1 with no contact and +1 with either leg down, and I'm adding a bias of about 5 to the do-nothing logit when that gate is on. I'm still checking whether the main engine should stay available after touchdown when the lander is falling fast.

I'm weighing whether the leg-contact gate can also keep the main engine on for fast descent, since a single bias can't switch the formula. Simply turning off the main engine after contact looks acceptable, because the hover term already keeps the descent speed near zero near the ground.

I'm settling the main-engine gate on contact: a large bias pushes the do-nothing choice up, and a small offset subtracts the |x| part so the main engine only fires when the lander is still dropping fast.

I'm checking that the gate's off-state doesn't leak too much into the do-nothing logit, so I'm tightening the tanh so the contact signal is sharper.

I'm going to zero out the existing weights and write the layers from scratch, starting with the gate and the angle and hover terms.

Rather than writing out every weight, I'm going to zero the unused hidden units in the second layer and set only the few I need. The output weights for those idle units can just be cleared, so their old columns stop mattering.

I'm zeroing out the unused layer-1 units, so their weights and biases are set to zero and they output nothing. That lets me focus on the few layer-2 units I actually need, setting their incoming weights and biases. The remaining output weights for idle units can be cleared too, which is a simpler edit than rewriting the whole second layer.

I'm laying out the first-layer units: one for the angle term, one for the target-angle clamp, one for the hover term, eight steps each for positive and negative x, and a leg-contact gate. Those units cover the sign and scaling of the angle and hover controls.

I'm defining the logits for the three heads: the do-nothing option gets a small constant plus the leg-contact bonus, the side engines take plus and minus the angle target, and the main engine takes the hover target with the same bonus minus a small offset. I'm checking that ties near zero are harmless, since the constant on the do-nothing logit breaks them. Next I'm looking at the precision of the angle target, which comes from 0.2 times the clipped term minus half the angle.

Setting up the first layer's angle unit with a gentler scale, then working out how the angle and angular velocity enter the target before I fix the second layer's gain.

I'm setting the first-layer angle and hover units to tanh of the scaled terms, then wiring the angle target into the second layer with a gain of 0.5 and the weights 0.1 and 1.0. The output weights for that unit go to ±2 on the side-engine heads.

I'm writing the hover term as a tanh unit on the vertical position and velocity, with a small weight on each, and I'm checking that the tanh stays nearly linear over the range it needs to cover. I'm also setting up the absolute-value approximation for x as a sum of shifted tanh steps.

I'm sizing the |x| approximation as a sum of shifted tanh steps, checking how the staircase behaves near zero and at larger offsets.

I'm folding the |x| staircase into the hover target: the smoothed sum is shifted down by 0.064 to cancel its offset at zero, which gives a constant of about 0.2024 plus small per-step weights.

I'm setting the hover unit's second layer so its output tracks the hover target, with a fixed bias and small per-step weights from the |x| approximation, and I'm routing that output into the main-engine logit.

Now I'm working out the gate's output weights, writing the tanh gate out with a scale factor of 5 so the do-nothing logit gets the leg-contact bonus.

Checking the leg-contact case: the do-nothing logit gets a large bonus, so the main engine only wins on contact if the hover term is high enough to beat it.

I'm checking where the legs sit relative to the lander center when they touch down, since the leg offsets and the joint angle affect what the y observation means at contact.

Now I'm checking the |x| layer-1 units: the positive-side steps get weight 10 on x with bias −10c_k, and the negative-side steps get weight −10 with the same bias.

Checking the offset at x=0 by summing the tanh terms, which gives about 0.0648, so I'll subtract that to get S'.

Checking the |x| staircase at x = 0.3: the positive-side steps sum to about −2.0, and the negative-side steps are nearly saturated at −1 each, so the total comes out close to −8.

I'm checking the |x| staircase at x = 0.3, where the sum comes to about 0.30. Subtracting the offset would be wrong away from zero, so I'll keep the full sum and accept a slightly higher hover target near x = 0.

Setting the angle-related first-layer unit next, after the hover and |x| weights are in place.

Working out the angle-correction units now: the target term comes from tanh of the scaled x and vx, giving 0.2 of it into the angle target. Then I'm pulling the angle and angular velocity into a second tanh unit, which approximates the damping part of the control.

Now I'm setting the remaining connections: the gate unit feeds the second-layer gate, and the idle units get their weights and biases zeroed out.

Now I'm checking the weight edits for the second layer: the gate and leg units feed the output heads, and the rest of the first-layer columns get cleared.

Still writing the first-layer weights...

Still writing the first-layer weights...

Still checking the weights against the heuristic: the target angle is a little high when the lander is moving fast sideways, but it stays within the clamp.

Checking the leg-contact case once more: with the gate active, the do-nothing logit sits around 5.04, so the main engine only fires if the hover term pushes it above that, and the side engines can't reach it.

Checking the leg-contact case numerically: the gate's tanh comes out near -0.995, so the do-nothing logit stays around 0.06 without contact and the bonus only kicks in on touchdown. Now I'm looking at why the original controller stalled, hovering near y≈1.15 and drifting sideways.

I'm looking at why the original controller stalled: it kept the main engine firing whenever vertical velocity dipped slightly negative, without much regard to altitude, so it hovered and never committed to descent.

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

