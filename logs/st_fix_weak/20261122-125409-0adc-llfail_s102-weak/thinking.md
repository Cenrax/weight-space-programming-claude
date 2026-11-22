I'm looking at why the policy keeps hovering: it fires the main engine about 73% of the time and climbs slowly while drifting sideways. Since it's rising rather than falling, the weaker-engine explanation doesn't quite fit, so I'm checking whether the engine is simply overused.

I'm settling on a hand-coded controller instead of the network: the gymnasium heuristic, with its hover and angle targets, leg-contact handling, and the threshold-based choice between main, left, and right engines. I'm writing out those formulas now.

Writing the hand-coded heuristic: the main engine fires when hover_todo beats the angle correction, and the side engines handle tilt. I'm now estimating the lander's mass from its polygon area to see whether the weaker main engine can still hold it up.

I'm working out the lander's mass and thrust-to-weight ratio: about 4.96 total, which puts the weaker main engine at roughly 1.4 times gravity, still enough to lift it. I'm now considering whether the heuristic's hover gain needs adjusting for that.

I'm checking the hover threshold against the lander's height and vertical speed, using the velocity scale to convert the observed vy back to real units. Near the center, the main engine fires whenever vy drops below roughly the negative of the height plus a small margin.

I'm working out the target descent rate from the height, which gives a sliding-mode line where the lander should fall at a speed tied to its current height. At the starting height that comes out to a fairly fast fall, so I'm checking whether the controller can actually stop it in the space available.

I'm working out how the sliding-mode target descent rate changes as the lander's height drops, converting the observed vertical speed back into real units to see how fast it is falling along that line.

I'm checking the sliding-mode target against the available thrust: the descent line requires a large upward acceleration once the lander is falling fast, and the weaker main engine can only supply a fraction of that, so it can't track the line at speed. Near the start the lander is still falling slowly, so it will speed up until it reaches the line, and only then will it need to decelerate.

I'm checking whether the lander can stop before it hits the ground, starting from a height of about 1.4 with a slight downward drift. Before the engine fires, it falls freely at roughly 10 m/s² until it crosses the target descent line, so I'm estimating how far it drops in that free-fall stretch.

Working out the free-fall time before the engine kicks in: solving the quadratic for when the lander's descent outruns the target line gives about 0.43 seconds, at which point it's falling around 1.1 in the scaled velocity units.

Working through the numbers with the weaker engine, the dive from about 1.0 doesn't have enough stopping distance: decelerating at 4 m/s² from a fall speed near 1.1 would need about 1.29 units of height, more than the 1.0 left, so the heuristic would crash. With the original engine the stop distance is about 0.69, which fits.

I'm now considering a different target: a descent line with a gentler slope, since the current one demands more upward thrust than the weaker engine can supply at high speed. Working out the right slope and offset so the lander can still stop before the ground.

I'm picking a gentler descent line, with the slope k around 0.5 and a small offset c, so the lander's required deceleration stays under the weaker engine's limit. Starting from a slow fall near y = 1.4, I'm estimating the worst-case initial speed and how quickly the lander would reach that line.

I'm loosening the slope to k = 0.4 with a small offset, which keeps the required deceleration around 2 m/s² and lets the lander settle gently onto the pad in roughly 278 steps. I'm now weighing c = 0.1 as a slightly safer margin.

I'm checking the hover trigger against the descent line, keeping a margin for the side engines that take priority when the angle error is large.

Next I'm setting the horizontal targets: the hover target rises with distance from center, and the angle target blends position and horizontal velocity, clipped to a small range. The angle correction then comes from that target minus the current angle and angular velocity. Once the legs touch, I drop the angle correction and only damp the vertical speed, so the engine stops firing and the lander settles. Then I need to wire up those two quantities, the angle correction and the hover signal, in the network.

Now I'm wiring up the network's first layer: one unit for the angle target, clipped to a small range with a tanh, so the controller can steer the lander's tilt.

Now I'm defining the first layer's angle unit as a tanh of the horizontal error and horizontal velocity, which gives a clipped target, and I'm planning a second unit that tracks the current tilt and angular velocity.

I'm now laying out the network's second layer, working out which on/off signals to compute from the angle target and the hover target.

Still writing the network's output-layer logits...

Still writing the network's output logits...

Still working out the network's second layer, with the logit units built from tanh features of the angle and hover signals.

Still working out how the legs-contact case gates the side-engine and hover terms in the network.

Still working out how the leg-contact gating fits into the first layer, so the side-engine and hover terms switch off once a leg touches.

I'm working out how to gate the main engine when a leg touches the ground, using a saturated leg unit so the side-engine and hover terms switch off. I'm also questioning whether cutting the side engines on contact is really right, though the heuristic does it that way, so I'll keep it.

I'm deciding to disable the main engine entirely once a leg touches the ground, rather than trying to keep the hover term working on contact, since that avoids lifting off when the lander is offset from center.

Still working out the hover term: I'm defining a modified hover signal that combines the vertical speed, the height error against the target, and a fixed offset, and I'll fire the main engine only when it's positive and beats the angle correction.

I'm working out the hover target for the modified controller: keeping the height target at 0.55 times the horizontal distance, and scaling the descent term by k, so the vertical speed aim becomes a function of how far above that target the lander sits.

Still working out the absolute-value term for the hover target, looking for a smooth even function of the horizontal position built from tanh units.

I'm considering whether to drop the absolute-value term from the hover target altogether, so the target stays at zero everywhere and the lander only drifts toward center through the angle correction.

I'm estimating the initial horizontal velocity from the one-step impulse on the lander's center and converting it to the observation scale, which gives a value around 0.8 that I'm checking against the earlier estimate.

Checking the remaining numbers: a 0.4 rad tilt with the main engine at full thrust gives roughly 5.4 m/s² of sideways braking, so I need to confirm the 4 m/s initial drift can be stopped inside the pad's ±2 m range.

I'm checking the main thrust direction next: the impulse depends on the sine of the tilt angle, which sets how much sideways braking the engine can provide.

I'm checking whether the hover target should scale with the descent gain k, and how much sideways braking a 0.4 rad tilt can supply against the required deceleration.

I'm checking the initial phase: if the lander starts with upward velocity it rises a little before falling, and at the line it only needs a modest deceleration.

Still working out the hover term's scaling against the descent gain, and whether the 0.55|x| height target needs to be multiplied by k too.

Checking whether k=0.5 is too aggressive: at the line the needed sideways deceleration would be about 3.4 m/s², which is too close to the roughly 4 m/s² available, so I'm leaning toward k=0.4 or a little lower. With k=0.35 the descent stretches out, and I'm working through the time to reach the ground from the line.

I'm settling on k=0.4 for the descent gain, since k=0.5 would demand too much sideways braking near the line. I'm also checking that the hover term, fired only when it beats the angle correction, won't let side-engine priority leave the lander falling during large tilt maneuvers.

I'm checking the touchdown speed, which comes out around 0.75 m/s, and that seems acceptable for landing on the legs. I'm also considering whether a bounce after contact could lift the lander off, but with the main engine off and the vertical speed small and upward, the hover term stays negative and won't fire again.

Checking whether the lander's body settles into sleep after touchdown, and tabulating the tanh-based approximation of |x| at a few horizontal positions to see how closely it tracks the true absolute value.

I'm testing a tanh-based stand-in for |x| with a smaller scale, and checking its values at x=0 and x=0.2 to see how closely it follows the true absolute value.

I'm checking how well a scaled tanh pair approximates |x|: the error is near zero around x=0, and the approximation tracks the absolute value roughly linearly over the 0.4 to 0.6 range.

Now I'm checking the absolute-value stand-in: the sum of two tanh units, minus a constant, roughly tracks |x| near the pad, and I'm setting the hover target to 0.55 times that value.

I'm folding the absolute-value stand-in and the y and vertical-speed terms into one hover signal, and I'm checking how the linear unit should be scaled so its range stays manageable.

I'm now combining the two tanh units for the absolute-value term with a linear unit in the height and vertical speed, so the hover signal sits in a manageable range. For the angle correction, I'm working out a similar tanh-based unit that mixes the horizontal position and velocity.

Checking the sign convention once more: a positive angle correction fires the left engine, which pushes the lander's top toward -x and rotates it counterclockwise, so the angle grows as intended.

I'm working out the absolute-value approximation for the hover term, using two tanh units in the horizontal position and a linear unit for height and vertical speed.

Writing layer-1 weights to repurpose the unit pattern...

Writing the weight matrices for the network now, setting the unused rows and biases to zero...

Writing the first-layer weights now, with row 0 handling the horizontal position and velocity terms.

Writing the remaining first-layer weights for the leg-contact unit...

Working out how the hover and angle terms combine with the gating, with the leg-contact unit scaled so the main engine shuts off on touchdown.

Writing the weights for the two gated outputs now, with the leg-contact term shutting the gate off on touchdown...

Still writing the hover and side-engine units for the second layer...

Writing the output-layer weights now: the main-engine logit gets a constant 0.2, while the two side-engine logits each pick up a gated term plus a 0.5 bias, and the final logit sums the hover and angle units minus one.

I'm checking the logit thresholds against the heuristic's priority: the main engine wins whenever its logit is 2, above the side-engine logits of at most 1. I still need to decide whether the side-engine conditions should override the main engine when a large tilt correction is needed.

Checking the trace from a starting point of x=0, vx=0.58: the angle target comes out around 0.36, and the horizontal correction term is positive, so the angle should increase toward pushing the lander back toward the pad. The hover term looks slightly negative there, so the side-engine branch stays quiet for now.

Now I'm checking the horizontal velocity: at 0.58 the angle target comes out near 0.36 rad, so the side engine fires to tilt while main stays off, and then the main engine takes over once the angle settles.

Checking whether a slightly smaller descent gain, k=0.35 or 0.3, gives more margin near the ground, since the target vertical speed there stays manageable either way.

I'm settling on k=0.3 for the descent gain, since the slower descent leaves more time for horizontal correction and the hover target scales with it.

Switching the descent gain to 0.3 and recomputing the hover signal, I'm folding the absolute-value stand-in into it, which gives a scaled tanh pair plus the height and vertical-speed term. That leaves the shared hover unit with coefficients of about 2.06 on each side-tanh and 3 as the offset.

Still working out the hover term's bias and checking how the angle target gets clipped to its limits.

Checking the hover term against the observed vertical speed: the descent gain is set so the main engine should cut in once the lander drops below its target, but the trace shows it still firing near y≈1.0–1.5 with vy slightly positive, so the net effect is a climb.

I'm noticing the network seems to have learned a hover-then-drift pattern: it tilts early to brake while firing, then stalls above the pad. The main engine decision looks almost blind to altitude, so it effectively regulates vertical speed toward zero, firing whenever the descent rate dips below a small positive threshold.

Writing out the first-layer weights for the network now.

Still writing the first-layer weights...

Still writing the third-layer weights...

Still writing the output-layer weights: the third-layer rows pass the hover and angle units through, with the main-engine bias kept low.

I'm checking whether the lander can drift off the pad if the hover target is too low near x=0.25, since the angle target there only nudges it slowly back.

Still working out the absolute-value stand-in for the horizontal offset, using the full Δ rather than half so the hover target stays conservative.

Now I'm working out the hover target when the lander is far out: with a 0.1 offset in the vertical-speed term and gain 0.3, the zero-velocity height drops to roughly 0.22, which is lower than the plain heuristic would put it.

I'm checking whether the hover-target gain is too weak: with the offset at -0.1 and k=0.3, the lander would count as landed for any |x| under roughly 0.4, which is too wide, so I need to raise the gain on the horizontal term.

I'm working out the hover-target gain for the horizontal offset: with g around 0.8, the descent stays tight near the pad, but larger offsets push the equilibrium height up too far to be useful.

I'm settling on a moderate gain of 0.5 for the hover target's horizontal term, since a larger one would push the equilibrium height too high when the lander is far out.

I'm working out how far the horizontal term should push the hover target: a gain around 0.6 lets the lander descend only once it's close to the pad, and higher up when it drifts far. The remaining question is how the angle control law handles that drift.

Still weighing whether a descent gain of 0.4 gives enough margin, and whether the hover target should scale more strongly with horizontal distance so the lander only touches down near the pad.

Still working out the hover term's horizontal part: I'm switching to the full offset Δ and setting the gain so the lander only touches down near the pad.

Still working out the hover term's coefficients, and checking the bias values for the gate and side-engine units.

Still working out the hover term's horizontal part at x=0.3, where the absolute-value stand-in gives about 0.34, and how much that lifts the target height.

Working out the hover term's coefficients now, rounding the horizontal gain to 0.6 and folding it into the descent bias, so the landing gate only opens near the pad.

Writing out the large weight matrices now, padding the rows with zeros to fill out the full width.

Still writing the weight matrices, starting with the first-layer rows and making sure the unused units are zeroed out.

Still writing the weight matrix rows, setting the first-layer values and zeroing the rest.

