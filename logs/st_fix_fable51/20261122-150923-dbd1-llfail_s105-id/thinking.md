The trace shows the lander hovering around y ≈ 1.0–1.2 for the whole episode without ever descending, firing the main engine 578 times, so the policy has learned to hover and times out with a return of -93.6. The plan is to redesign the network as a hand-crafted controller, repurposing hidden units since they can be reassigned.

I'm writing a heuristic controller that uses the angle and hover errors to choose thrust, and I'm checking the leg-contact override that reduces fall speed after touchdown.

Still working through the heuristic's action selection logic...

Now I'm working out how to map the heuristic's priority rules onto argmax logits: the main engine should win when hover_todo is large and above the threshold, with the side engines taking over when the angle error dominates.

I'm checking that the heuristic's decision rule can be matched exactly by argmax over four logits: a constant threshold for nothing, and k times the angle and hover errors for the side and main engines. With the threshold set to 0.05k, the choice lines up with the heuristic's priorities. Next I need to express angle_todo and hover_todo as linear functions of the hidden units, including the clip, the absolute value, and the leg-contact override.

Now I'm working out how to get tanh units to behave linearly over the small range the heuristic needs, so the next layer can scale them up, and whether tanh's saturation can stand in for the clip on the angle target.

I'm checking whether tanh's saturation can stand in for the clip on the angle target, scaling the argument down so the squashing stays roughly linear near zero. For the absolute value I'm considering a tanh-based approximation, though a direct product doesn't fit in a single unit.

I'm considering how to get |x| out of tanh units, since a single unit can't produce the absolute value directly. One option is to build relu from a tanh in the second layer, which would let the absolute value come from relu(x) + relu(-x).

I'm considering how to get |x| out of tanh units, since a single unit can't produce the absolute value directly. One option is a staircase: a sum of shifted tanh units whose slopes approximate a linear ramp across the input range.

I'm checking whether a sum of shifted tanh units can approximate the absolute value as a staircase ramp, since the spacing of the shifts sets the slope. That would take many units, but we have 64 to spare, so I'm asking whether exact |x| is even needed for hover_targ = 0.55·|x|.

I'm considering whether |x| is really needed, since the horizontal correction only has to be strong enough to bring the lander onto the pad. A simpler altitude target might do, but landing still requires |x| to be small at rest. One route is to get |x| from a second-layer tanh unit combining a near-linear unit of x with a near-step unit of x.

I'm working out how to get a relu-like shape from a tanh unit: if a large negative bias pushes the input to saturate when x is negative, the unit flattens at -1 there and stays roughly linear for positive x, which could serve as the ramp I need.

I'm checking whether tanh units can approximate the absolute value: a single sign-dependent unit flips the whole range, so I'm looking at whether a staircase of shifted tanh units could ramp |x| instead.

I'm sketching a V-shaped |x| out of tanh units: one set tanh((x − c)/w) rising for positive x, and a mirrored −tanh((x + c)/w) that rises for negative x, with the centers at 0.1 and 0 as the starting points.

I'm noting that the drift in x from 0 to about 0.57 during hover matters, since the heuristic's angle target is zero and the initial random velocity is what pushes the lander sideways.

Still weighing whether |x| is worth the extra units, since a smooth approximation of 0.55|x| via a ramp of tanh units might be enough to keep the lander centered.

I'm weighing whether a layer-2 tanh unit that mixes a near-linear read of x with a sign-like gate can produce the gating effect I need, without an explicit product.

I'm testing whether a pair of tanh units, one gated by a sign-like unit, can give a relu-like shape, with the gate adding a correction so the negative side goes to zero.

I'm checking the glitch at x=0: the sign-like unit is still transitioning there, so the correction term shows up as a half-sized offset near zero, which would spoil the relu-like shape I'm after.

I'm checking whether a slightly wrong value near x=0 actually matters, since a narrow transition would limit the glitch to a tiny region, and I'm weighing if a small negative target there could be harmless.

I'm looking at whether a smooth, two-tanh "well" centered at x=0 can stand in for 0.55|x|: its depth at the center and its fall-off beyond about 0.3 would need to match the absolute-value target closely enough to keep the lander centered.

I'm checking whether a well-shaped function centered at x=0 gives a usable altitude target: with a c of 0.3, it reaches about 0.28 at |x|=0.3 and saturates near 0.58, which is slightly higher than 0.55|x| but still reasonable.

I'm settling on two layer-1 units, tanh((x−0.3)/0.15) and tanh((x+0.3)/0.15), to form the hover target without an explicit absolute value. They'd have to pass through the second layer to reach the outputs, so I'm checking whether scaling the intermediate units down keeps the logits in a usable range.

I'm weighing whether to compute the hover and angle targets entirely in the second layer as a linear combination, since that keeps the output layer a simple read-out. I'm also checking whether letting tanh saturate softly still keeps the comparison between the two targets correct, because tanh is monotone so the ordering should survive.

Each of the two targets can go straight into a layer-2 tanh unit, since tanh is monotone and the comparisons between them survive the squashing. The output logits then only have to read those units.

I'm wiring the leg-contact override into the same layer-2 scheme, and I'm using one layer-1 unit, tanh(1.25x + 2.5vx), to get a soft-clipped angle target of about 0.4 times that value.

I'm figuring out how to turn off the angle and hover targets once a leg touches the ground, since tanh units can't gate multiplicatively. After contact the angle target should drop to zero, and the hover target should reduce to just damping the vertical velocity, so the engine only fires when the lander is still falling fast.

I'm checking what happens after the legs touch down if the override is left out: the angle target would be about 0.5x, so with x up to 0.2 the side-engine term stays just under the firing threshold. But a landing at x=0.25 would push it over, so the lander could keep firing and never settle.

I'm checking the hover target at the ground: with y near zero and |x| up to 0.2, the target is only about 0.11, so hover_todo comes out around 0.055 and the engine stays off.

I'm checking how the hover target behaves near the pad: at |x|=0.2 it comes to about 0.105, nearly the same as before, so the override is still needed. Once a leg touches, I want the hover term to reduce to just the vertical damping, which means gating the hover unit with a large negative bias from the leg contacts.

I'm weighing a second gating approach: splitting the hover term into an airborne unit that the leg contacts switch off with a large negative input, plus a separate unit for the post-touchdown case.

I'm working out a layer-1 unit that computes a soft "any leg touching" signal, using a steep tanh of the summed leg contacts shifted by half, so it switches cleanly between no contact and contact.

Writing the gating units for the hover term now...

I'm working out the sign and offset terms so the output logits can read off a gated hover unit, and checking that the leftover constant of roughly minus one is negligible with a large gate.

I'm setting the hover and angle logits to carry a +1 offset so that the gated units read as zero on the ground, and I'm making sure the constant terms for the other logits match that offset.

Writing the output bias terms now, with the constants for the hover and angle logits set so the gated units read as zero on the ground...

Settling on k = 4 for the tanh scaling: the saturation threshold stays well below the typical hover and angle magnitudes, and the values remain distinguishable in float32, so the comparisons between the targets should survive.

I'm scaling the linear-regime inputs (y, vy, angle, angular velocity, x, vx) through tanh with a factor s chosen so typical values stay under about 0.5. The layer-2 weights would then be the coefficients divided by s, which should keep the hover and angle comparisons intact.

Setting the output weights aside, I'm now checking which hidden-unit columns need zeroing: replacing whole W2 rows might be simpler than 64 individual edits per column.

Still working out how to zero the other hidden units' contributions into the gated columns, weighing whether to rewrite whole W2 rows or make individual entry edits.

I'm settling on replacing the whole W2 matrix instead of editing columns one entry at a time, since zeroing the contributions from every other hidden unit is simpler as full rows.

Now I'm deciding how to write out the rest of the W2 matrix: either as full 64-number rows with zeros in the unused columns, or as individual entry edits.

Now I'm deciding how to write the weight matrices: whole rows with zeros in the unused columns, since rewriting W2 that way is more compact than individual entry edits. I'm also replacing W3 and W1 the same way so only the units I'm using carry nonzero weights.

Rather than editing the W2 columns one entry at a time, I'm going to overwrite whole weight rows, with zeros in every column except the ones I'm using. That covers W1, b1, W2, b2, W3 and b3.

I'm realizing that if the unused first-layer units have zero weights and zero bias, their tanh outputs are exactly zero, so their second-layer rows don't matter. That means I only need to write second-layer weights for the units I'm actually using, and I can zero out the output weights for the rest.

I'm planning to zero out the unused hidden units by setting their first-layer weights and biases to zero, so their tanh outputs are exactly zero and their second-layer rows don't matter. That lets me write only the weights for the units I'm using, including the W1 rows, b1, the relevant W2 rows, b2, and the W3 rows for the active second-layer units.

Working out the first-layer units now, starting with one that approximates the angle target from x and vx.

Working out the remaining first-layer units, I'm giving the angular velocity its own tanh unit and sketching how the height term could be squashed too.

I'm checking how far the saturating tanh on height pulls the hover estimate down near the top of the range. At y around 1.4 with vy at -0.5, the true hover command is about -0.45 and the squashed version is about -0.35, so both stay negative and the main engine stays off.

Now I'm checking whether the tanh squashing of velocity and height still keeps the engine-firing decision right, especially at high falling speeds where the estimate gets shrunk.

Still working out the well units for the hover target, checking the constants at a few x positions.

Setting the legs signal to a sharp tanh with a bigger scale, so the no-contact case comes out essentially at -1 and the small leftover is negligible.

Writing the gated hover unit for the first layer now, scaling the height and velocity terms and subtracting the leg-contact gate.

Still working out the gate weights for the hover output, setting the coefficients on the well units and leg-contact gate so the air-state logit comes out right.

Checking the sign of the hover gate: with the leg-contact term at its ground value the air-state logit should saturate well below zero, and the margin is large enough that the leftover is negligible.

Still working out the output weights for the active-air unit, where the angle and angular-velocity terms get their coefficients.

Still writing the output-layer weights for the air-state units...

Checking the W3 rows against the output logits, the units I'm using carry the right weights and the unused second-layer units stay at zero.

Now I'm checking the tie-breaking and thresholds for the air case: the hover unit has to beat both the angle units and the 0.05 cutoff, and if both the hover and angle logits saturate at 1 the lowest index wins.

Checking the hidden-unit saturation limits now: the hover-side pre-activation tops out near 4.4, which still gives a tanh value around 0.9997, so the comparison with the angle units stays well-defined.

Checking the saturation margins on the angle and angular-velocity units next, since tanh flattens out the magnitudes when the lander is tumbling, and whether the heuristic's prioritization still holds there.

Now I'm comparing the heuristic's hover targets with the smoothed well approximation at a few horizontal offsets, where the tanh version comes out somewhat smaller near the pad and larger farther out.

Checking how far the hover target climbs at larger horizontal offsets: around |x|=0.6 it reaches about 0.57, which is higher than the heuristic's 0.33. That makes the lander stay higher and come back more slowly, at the cost of extra fuel, and it could prompt a climb if the lander sits low far from the pad.

Weighing whether a higher hover target is actually a problem: the main engine only fires when the hover term beats the angle term and clears 0.05, so a raised target makes the lander climb gently rather than jerk. I'm also checking that the roughly 250–400 step typical landing still fits comfortably inside the 1000-step limit.

Checking how fast the lander falls under this hover target: with the target at 0, a height near 1 implies a descent rate near 1, which seems quick, but the observation scale of vy is small (about 0.133 per unit of velocity), so it is roughly a 50-step fall from the top.

Checking the free-fall estimate: gravity adds roughly -0.027 to vy each step, and the main engine stays off until the hover target drops below the threshold, so the descent speeds up as the lander gets lower.

Checking the free-fall timing: the engine should fire within about two steps, and then the descent settles into a rate tied to the current height.

Working out how the descent rate relates to height, I'm estimating the fall near the ground at roughly 0.75 m/s at touchdown.

Next I'm weighing whether the heuristic's success rate holds up, since I recall it landing most episodes but sometimes missing the pad or crashing. Adjusting the horizontal gain so the lander can reach the pad more reliably is the next thing to look at.

Now I'm checking how much horizontal velocity the lander starts with, since at about 0.6 in observation units that's a large drift to cancel. The tilt target would saturate at 0.4 rad, and I'm still working out how much main-engine thrust that tilt can actually produce.

Now I'm estimating the lander's mass from its polygon and leg areas, and checking how much velocity change a single main-engine impulse would give per step.

Estimating the horizontal thrust from the tilted main engine: at a 0.4 rad tilt, it covers about 3.9 m/s² on average across the duty cycle, enough to cancel the initial drift in roughly 37 steps. Still, I'm wary that this heuristic can overshoot the pad when the starting push is strong.

Now I'm checking the side-engine torque, which depends on orientation, though the heuristic still works despite that. If only one leg touches on a tilted landing, the angle correction drops to zero and the lander relies on physics to settle.

Checking whether the lander goes to rest on the pad: once it stops moving and the main engine stays off, the vertical velocity term is zero, so it falls back to no firing.

Checking whether a leg losing contact for a moment could trip the main engine: at x around 0.2 the hover target rises enough that the threshold might be crossed, so I'm looking at the resting height of the lander's body relative to its legs.

Now I'm working out where the leg centers end up relative to the lander's body, since the joint anchors start out offset and the first physics step pulls them together.

Now I'm estimating where the lander's body rests: the leg bottoms sit about 0.85 below its center, which puts the observed height near 0.04 at rest.

I'm checking whether the leg-contact edge case matters: with the hover target at x=0.2 the main engine would still stay off, since the computed term is about 0.0375, below the 0.05 threshold. Only well beyond the pad would it fire during a bounce, which is already a failure case anyway.

Now I'm checking the leg-contact unit: its input is a weighted sum of both leg flags minus a bias, squashed by tanh, and I'm tracing which weight row feeds it.

Now I'm checking the hover target's shape once more: it dips to zero at the pad and settles near 0.58 far out on either side. The height-term pre-activation is next, combining the scaled hover target with the height and vertical velocity terms and the leg-contact bias.

Now I'm folding the hover-target and height terms into the pre-activation for the air-mode unit, then matching the remaining tanh inputs to their weight rows: the angle, angular velocity, and the x-velocity term each feed in with their own coefficients.

Setting the output weights for the angle-correction unit now: the angle target term reduces to 0.2 times the first unit, since the remaining pieces cancel out.

Writing the weight rows for the air-mode and angle units now...

Writing the weight rows for the output units now...

Writing the weight rows for the output units now...

Writing the weight rows for the output units now...

Writing the output-unit weight rows now...

Checking the sign of the hover and angle terms: scaling them by 4 gives 2·targ − 2y − 2vy for the hover part and 0.8u1 − 2u2 − 4u3 for the angle part, which matches the weights I wrote.

Now I'm thinking about whether the heuristic's horizontal gain is too weak, since a strong initial push could carry the lander past the pad before the angle correction catches up.

I'm going over the horizontal gain to see whether a stronger push toward the pad would be worth it, though the hover target already gives the lander enough time to correct. I'll leave the gains as they are. Episodes under this controller should settle on the pad and sleep well before the 1000-step limit.

Looking back at the trace, the lander never really descends: it sits around y ≈ 1.0–1.2 with vy near zero, and the main engine fires on most steps. The output bias favors action 2 and the main-engine logit outweighs the others, so the policy has effectively learned to hover rather than land.

Now I'm pinning down why the policy hovers: the main-engine bias is the largest of the four, and several hidden units respond strongly to vertical velocity, so vy is being held near zero rather than driven negative.

Now I'm reading the first-layer weights for the altitude and vertical-velocity inputs: the y row is weak, with no weight above about 0.36, while the vy row is strong across many units. So the main-engine decision mostly tracks vertical velocity and barely depends on height, which would explain why the lander settles at whatever altitude it reaches. That reading is my inference, not something I've verified. I'm also noting the side-engine firing alternates and nets little drift, so the lander wanders slowly but never descends. Next I'll write out the first-layer weight rows.

Still writing first-layer weights...

Still writing first-layer weight rows...

Still writing first-layer weight rows...

Still writing the second-layer weight rows...

Still writing the weight rows...

Now I'm checking the angle target: the hard clip at 0.4 in the heuristic versus my tanh version, which gives weaker tilt at mid-range distances. A sharper slope would bring it closer, though it overshoots a little at small offsets.

Now I'm checking how far the lander drifts per step with the side engines firing at a small tilt, to see whether the pad can be reached in time.

Checking the horizontal timing now: at x≈0.6 with vx near zero the lander should accelerate back toward the pad, settling near vx≈-0.3, and the return should take roughly 200 steps, which fits well inside the 1000-step limit.

Now I'm reconsidering the horizontal gain: a slightly steeper angle target would track the heuristic more closely, though the current slope is close enough for a return within the step limit.

Still working out the horizontal gain: I'm settling on a value for c that keeps the tilt close to the heuristic near the pad while staying strong enough to pull the lander back from farther out.

Checking the pad-edge case: at x≈0.2 with the lander low and legs off the ground, the hover term stays under the firing threshold, so the main engine won't kick in by mistake. Near the pad center, at x≈0.1 and y≈0.03, the target drops to about 0.017, so the hover term goes slightly negative and the lander should just descend.

Checking the starting state now: with the first observation, the angle target comes out to about 0.36, and I'm working out the angle correction from there.

Checking which way action 1 pushes the lander: it should tilt the nose in the direction that increases the angle, and I'm tracing the impulse signs to confirm.

Checking the torque sign for the orientation engine: firing it pushes the lander sideways at a point above the center, which spins it counterclockwise, so the angle grows and action 1 is the right choice for a positive angle error. For the main engine at a tilt, the thrust direction rotates with the angle, so I'm working out the impulse components.

Checking the torque sign on the orientation engine, I see that a positive angle means the nose tilts counterclockwise and thrust pushes back toward the pad, so the angle target is consistent with the heuristic. In air the hover term saturates to a fixed value, so the leg-contact logic shouldn't interfere, and I'm checking the float precision of the larger constants.

Now I'm checking the sign of the main engine's logit against the side engines, to confirm that firing in the air only happens when the hover term is large enough.

Now I'm settling on the horizontal gain and checking the pad-edge and starting-state cases against the heuristic.

Still writing first-layer weight rows...

Still writing weight rows...

Still writing weight rows...

Still working through the weight rows and the sign checks on the main engine.

Now I'm wrapping up by writing the explanation: I'll describe the controller, how the legs gate the hover logic, and why tanh keeps the argmax comparisons intact, plus how the exact zeros leave the unused units inert.

