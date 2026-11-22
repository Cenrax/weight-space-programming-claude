I'm going to design the policy by editing the network weights directly, so the network imitates a known controller from gymnasium's heuristic. The heuristic sets a target angle from a weighted sum of two state values and clamps it to a fixed range.

Still working through the heuristic's hover and angle conditions, matching them to argmax logits.

I'm weighing whether to skip the leg-contact branch of the heuristic, since ignoring it might let side engines fire on touchdown and keep the lander awake. I'm also checking whether hover_todo stays near zero once the lander rests on the legs, with y close to zero and the horizontal offset small.

I'm checking whether the angle target stays small enough near rest, since at x=0.2 the angle correction lands right at the threshold. To keep the lander from firing on touchdown, I'm thinking about gating the leg-contact case with a saturating second layer.

I'm going to make the leg contact case simpler by adding a large bonus to the action 0 logit whenever either leg touches, so the lander mostly does nothing once landed. I'm wondering whether that is risky, since the heuristic would still fire the main engine if the vertical speed is strongly negative.

I'm going to suppress the angle terms on contact and lean on the hover term, which near the ground is roughly -0.5 times the vertical speed. I'm considering a leg bonus on the action 0 logit, at a moderate size, so the lander still fires the main engine when it is descending fast.

I'm setting the leg bonus to about 0.5 per leg, so both legs together add roughly 1.0 to the action 0 logit. That should keep the side engines quiet after touchdown, while the main engine still fires if the landing speed is strongly negative.

I'm thinking about using tanh as a soft clip, so the angle target becomes a smooth bounded function instead of a hard clamp at ±0.4. I'm also considering how to get the absolute value of the horizontal offset for the hover target, since tanh alone can't produce it.

I'm stuck on how to get |x| for the hover target, since tanh units can't produce an absolute value directly. Pairing tanh(b+kx) with tanh(b-kx) gives an even function, but it only behaves like a quadratic near zero, not like |x|, so I'm looking at other options.

I'm looking for an even function that approximates 0.55|x| over the range of x I care about, since tanh units can't produce an absolute value directly. A quadratic-like shape or a sum of shifted tanh terms might work, or I could simply drop the hover offset term.

I'm considering approximating |x| as a sum of shifted tanh units, matching its derivative piecewise across the range of x I care about.

I'm considering approximating |x| as a sum of shifted tanh steps: the ramp max(0,x) can be built from tanh units centered at spaced points, and |x| is just the ramp plus its mirror, so about 20 units would cover the range.

I'm considering a smoother option with fewer units, since |x| could come from a log-cosh shape, and I'm also thinking about building an even function from tanh(b+kx) + tanh(b-kx) minus a constant, which would behave like a quadratic near zero.

I'm checking whether a quadratic term can stand in for |x|: the even combination of shifted tanh units behaves like x² near zero and levels off for larger offsets, so I'm looking at how closely its shape tracks 0.55|x| over the range that matters.

I'm testing the tanh-based approximation of |x| numerically, setting b=0.66 and k=3, and checking how the resulting curve compares to 0.55|x| at small offsets like x=0.1 and x=0.2.

I'm checking the tanh-based approximation of |x| point by point, getting roughly 0.07, 0.25, 0.48, 0.87 and 1.10 at offsets of 0.1 through 0.8. Scaling by about 0.4 brings those close to the 0.55|x| target at the small offsets that matter.

Now I'm checking the starting state and the angle target formula, since the remaining hover and angle terms depend on how the scaling works out.

Now I'm working out how to route these features to the logits: layer 1 computes the needed values, and layer 2 passes them through nearly linearly by keeping the inputs small, so the output weights can recombine them.

I'm settling on a scheme where layer 1 holds the leg, angle, and hover features and layer 2 relays them as near-linear tanh units, so the output weights can scale them back into logits. The leg bonus gets its own relay unit, and the remaining layer 1 units need their outgoing weights zeroed so they don't leak into the logits.

Now I'm assigning the weights between layers: zeroing out the unused layer-2 output rows, and setting the layer-2 units that are actually used to relay values.

I'm weighing whether to set the unused layer-1 units' outgoing weights to zero, or to rewrite the layer-2 columns that feed the angle, hover, and leg relays one by one.

Still writing the weight assignments, now laying out the relay units and how the hidden layers get zeroed out.

I'm settling the weight layout now: the used layer-1 rows get full rewrites, unused layer-2 units stay at zero because their biases and incoming weights are cleared, so only the output rows for the active relays need editing. Next I'm defining the first layer-1 unit as a tanh of the scaled angle-target combination, (0.5x + vx)/0.4.

Now I'm defining the first layer-1 unit as a tanh of the angle-target combination, and planning to set the angle and angular-velocity terms into a second linear-ish unit. Two more units will build the even hover term from shifted tanh units, and a final unit will carry the vertical position and speed.

I'm laying out the layer-2 relays now: the angle and hover terms are each passed through a scaled tanh so they act close to linearly, and the leg contact signal gets its own relay.

Now I'm setting the layer-2 relay weights: the angle and hover terms each go through a tanh scaled by α, with the leg contact signal getting its own relay unit.

Now I'm settling the output weights: a ×10 scaling on the angle and hover relays turns them into the left-right and main engine logits, and the leg contact bonus goes onto the nothing-firing logit.

I'm checking whether the main engine would ever fire at touchdown: with the leg bonus on the nothing-firing logit, it seems to need a very large downward speed before it does. I'm also wondering whether committing to landing that way is safe if the leg touches at a moderate descent rate.

I'm checking whether the main engine would ever fire at touchdown, and it looks like it would only need a strong downward speed, so a gentle landing should be fine. The hover equilibrium sits near vy ≈ -y, which puts the descent rate at touchdown around -0.1.

Checking the landing case now: once the legs touch and the helicopter is at rest, the leg bonus keeps the do-nothing action ahead of the side and main engines, so it stays idle until the episode ends.

Checking the tie-breaking next: the constant 0.05 bias on the do-nothing logit, against the angle and hover logits, lines up with the heuristic's thresholds. Since the network's argmax picks the same action the heuristic would, the structure is equivalent. I'm also confirming the tanh approximation errors are small at the values that matter, about 0.003 at a unit argument.

Now I'm checking the heuristic's angle formula, which is built from the state's first and third entries, and confirming that the sign convention matches this environment.

Still writing out the heuristic's angle and hover conditions, including the leg-contact override.

Now I'm checking how the heuristic turns its targets into the discrete action, including the leg-contact override and the thresholds that pick between main, left, right and nothing.

Checking the sign convention next: positive angle tilts the lander so its thrust pushes it left, which matches the heuristic's clamped target for a lander that sits to the right of the pad.

Writing out the layer-1 weight assignments now, unit by unit.

Writing out the remaining layer-2 weights now, setting the relay rows and the bias on the hover unit.

Still checking the hover and angle terms: the layer-2 relays come out to roughly 0.1 times each heuristic target, so the tanh approximations should stay close to linear.

Now I'm setting the remaining layer-3 weights, so the row for each hidden unit beyond the first six stays zero and those units pass nothing to the logits.

I'm double-checking the starting velocity: at t=0, vx is about 0.578, which makes the angle target roughly 0.36, so the heuristic's clamp still handles it. In the air at the start, the hover target comes out to about -0.45, so the lander simply falls until the standard heuristic takes over. I've also confirmed that the hover term F matches the two tanh units for the shifted horizontal offset.

Now I'm looking at why the network hovers around y≈1.05 instead of descending. The main-engine logit seems driven mostly by vertical speed rather than altitude, so it holds vy near zero wherever it is, which would explain the learned hover.

Writing out the first-layer weights now, filling in the input rows for position, velocity, angle and leg contact.

Still writing out the zero-padded rows for the first-layer and second-layer weights.

Writing out the weight rows for the first layer now.

Writing out the remaining output weights and bias for the policy network now.

