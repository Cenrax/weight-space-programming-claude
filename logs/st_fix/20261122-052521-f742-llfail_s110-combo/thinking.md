I'm working out why the policy hovers near y≈1.0 and never descends, and I'm planning to fix it by hand-wiring the network to approximate gymnasium's heuristic controller, since I can't test the result directly.

Still working through the heuristic's angle and hover terms, approximating the abs and conditional logic with linear network units.

I'm weighing whether to drop the 0.55·|x| hover term, since abs isn't directly expressible with these units. Dropping it might make the lander land off the pad sometimes, so I'm considering an even approximation built from tanh terms.

I'm trying to approximate the |x| hover term with an even function built from tanh units, since a sum of shifted tanh terms gives a quadratic-like shape near zero. That would let the network keep the hover-higher-when-far-off behavior without a true absolute value. I'm still deciding whether the added complexity is worth it, or whether dropping the term is acceptable.

I'm seeing that the logits can be linear in the hover and angle quantities: setting them to [0.05, A, H, -A] reproduces the heuristic's argmax exactly, so the only real nonlinearity left is in the |x| hover term.

I'm settling on a scale for the tanh units: a small factor keeps them near-linear, so the A and H terms can be passed through cleanly to the output logits.

I'm settling on a small scale for the layer-1 tanh units so they stay near-linear, then zeroing the output weights on everything I'm not using. Next I need to get the layer-2 units to depend only on the specific layer-1 units I've chosen.

Weighing whether to zero the columns of W2 one element at a time, which would mean about 72 edits per layer-2 unit, or to rewrite whole rows instead.

I'm considering whether to zero the unused layer-2 columns one element at a time, or to instead push the unused layer-1 units into saturation with a large bias, so their constant output can be absorbed by the layer-2 biases.

Rather than zeroing each of the roughly 70 incoming weights for every layer-2 unit, I'm considering saturating the unused layer-1 units with a large bias so they output a constant, then absorbing that constant into the layer-2 biases.

I'm weighing whether to zero the 72 incoming weights for each layer-2 unit I need, which comes to about 144 edits for the two units carrying A and H, plus a few W1 column edits.

Zeroing the W3 rows for the unused layer-2 units is simpler than compensating constants through b2 and b3, which would mean summing about 70 numbers per logit.

Zeroing every unused layer-1 unit, rather than editing roughly 144 layer-2 weights one at a time, seems like the cleaner route.

Zeroing every unused layer-1 unit through its weights and bias means only the used ones feed layer 2, so I can skip editing the W3 rows for the unused layer-2 units.

I'm now planning the leg-contact handling: when a leg touches down, I want the angle term zeroed and the hover term reduced to a soft descent, which means a gating term that switches the main-engine signal off once the legs are on the ground.

I'm checking whether the leg-contact case needs its own term at all: near the ground y is close to 0, so the hover target already reduces to roughly -0.5·vy, matching the heuristic's touchdown behavior. That means I can leave the hover logit alone and only deal with suppressing the side engines once the legs are down.

I'm now checking how the side engines should be suppressed once a leg touches down, by adding a large negative term to their logits gated on the leg contacts. For the hover logit, the |x| term is still on the table, and I'm working out what the heuristic's descent rate implies for when the main engine fires.

I'm checking whether a symmetric |x| term can come out of tanh units: a difference of two shifted tanh curves gives an even bump around zero, and I'm considering whether that's close enough to keep the hover-higher-when-far-off behavior.

I'm checking how to get |x| from tanh units: a difference of shifted tanh curves gives a bump that is roughly flat near zero and rises toward 2 away from it, but it isn't zero at the origin yet, so I need to tune the scale and offset.

I'm trying to express the 0.275·|x| hover term with tanh units, using a difference of shifted tanh curves to get an even, roughly |x|-shaped bump. The constant offset still needs tuning so the value is near zero at the origin.

I'm checking whether a bump built from two shifted tanh curves can stand in for 0.275·|x|: with k=2 and d=0.5, the difference is about 1.52 at the origin and falls off as |x| grows, so I'm testing how closely the shape tracks a linear |x| over the range I care about.

I'm checking the numbers for the bump approximation: with k=2 and d=0.5 the difference grows roughly quadratically near zero, so it isn't truly linear. Even so, I'm planning to match the 0.55|x| target at x=0.3 by choosing a scale of about 0.745.

I'm checking whether a bump built from tanh units can approximate |x| well enough, and the quadratic shape near zero means it won't be linear. Matching the hover term at one point would overshoot further out, so I'm looking at whether a quadratic target fits better.

I'm weighing whether the |x| hover term is worth keeping at all, since the lander's initial drift is small and the heuristic's descent is driven mainly by height and vertical speed.

Working out how fast the lander descends under the heuristic: vertical speed is about 0.133 times the raw velocity, and height changes roughly 1.125 times the vertical speed per second.

Working out the horizontal side now: the heuristic's angle target leans on x and vx, so the lander tilts to counter drift, and I'm checking which way positive angle points in Box2D.

I'm checking whether the |x| bump is worth including: the heuristic already steers back toward center through its angle target, so the drift should stay small, and a modest bump approximation seems reasonable.

I'm working out how to express the 0.275·|x| hover term using tanh units: the |x| shape comes from a bump built out of two shifted tanh curves, with the constant offset folded into the second-layer bias.

I'm testing a bump built from two shifted tanh curves, with d=0.3 and k=3, to see how closely its difference tracks |x| near zero.

I'm checking how well a bump built from tanh units fits 0.275·|x|: dividing the bump's values by the target gives ratios that drift from about 2 up to about 7, so the shape isn't linear. Scaling by 1/6 brings the values in the right range, but the fit is still rough.

I'm setting the angle target as a soft-clipped tanh unit of 0.5x + vx, scaled to ±0.4, so the angle correction becomes a weighted mix of that target and the current angle and angular velocity.

I'm setting up the angle-correction part of the network now: a tanh unit for the clipped target (1.25x + 2.5vx), and a linear-ish piece for the angle and angular-velocity terms.

I'm checking the sign convention for the side engines: the heuristic fires the right engine when the angle correction is negative, so logit1 should carry A and logit3 should carry -A.

I'm now expressing the hover term's y and vy dependence through a scaled tanh unit, and building the |x| bump from tanh units with offsets to match the rest of the hover logit.

Setting the bias terms on the hover logit next: the |x| bump's constant part goes into the layer-2 bias, and the two tanh units get opposite small weights.

Now I'm giving the leg-contact term its own layer-1 unit and passing it through to the side-engine logits, then checking whether the hover logit should also shift once the legs touch down.

I'm checking what the leg-contact and position terms do at rest: the |x| bump at a small offset should stay under the 0.05 threshold, so the main engine shouldn't fire once the lander has settled on the pad.

I'm now wondering whether the leg-contact term should also lower the hover logit, since the main engine would otherwise fire at rest once the lander touches down. Adding a small negative term on the legs could keep it from lifting off, but it would also weaken firing on a fast touchdown, so I need to know where y sits when the lander is resting.

I'm estimating where the lander's center sits when it rests on the legs: the leg anchor is about 0.6 below the center, and the leg's tip extends a bit further, so the resting height should come out close to the helipad level.

I'm checking the main-engine threshold at rest now: with the leg term set to 0.05, the |x| contribution stays under the cutoff while the lander sits on the pad, but at x≈0.4 it pushes the hover logit just over 0.05, so it would still fire off-pad.

I'm settling on a leg-contact coefficient of 0.1, since a smaller one lets the main engine fire off-pad at x≈0.4 and a larger one still leaves a fast touchdown able to trigger it.

Now I'm working out the leg-contact term for the main engine logit, since a constant leg offset of 0.1 would keep it from firing at rest off the pad.

Now I'm checking the scaling of the logits: logit1 should be 10 times a tanh of the pre-activation for the angle term, about 0.1 times A, and I'm verifying the layer-1 weights for that angle unit, setting the angle and angular-velocity coefficients to -0.05 and 0.

Setting the hover-unit weights now: the angle unit gets its 0.1 scaling and the target-tanh contribution adds 0.02 on top. For the hover logit I'm wiring a layer-1 unit on y and vy, plus two shifted tanh bump units on x.

Setting the remaining layer-2 and output weights now: the hover bump units feed the hover logit, the leg unit drives the side and main logits, and the main logit gets a fixed bias.

Now I'm filling in the first-layer weight rows, matching each input to the units it feeds: the x row drives the target unit and both bump units, while the y and vy rows feed the hover unit.

Still filling in the weight matrices, now the remaining layer-2 and output weights.

I'm checking the trace diagnosis: the policy sits near y≈1.0 for about 1000 steps with vy hovering around zero, so it's balancing gravity instead of descending.

Writing out the weight matrices now, row by row.

Writing the weight matrices now, filling in the rows and the bias vectors.

I'm checking the fit for the network's units, confirming the main and side engine thresholds hold at rest, and then writing out the weight matrices row by row.

