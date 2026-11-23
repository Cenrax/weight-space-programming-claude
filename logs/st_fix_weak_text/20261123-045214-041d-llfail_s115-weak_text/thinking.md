I'm trying to work out why the policy just hovers and never descends. It seems to hold altitude near 1.1 with almost no vertical speed, so it looks like it's fully counteracting gravity with the main engine, probably because it was trained on the stronger engine and is now overcompensating with the weaker one.

I'm going to replace the hovering policy with a hand-written controller, since I can't run code to tune the learned one. The plan is a known heuristic that uses the angle and hover targets to choose between the engines, and I still need to check how the weaker main engine changes the numbers.

Now I'm working out the lander's net upward acceleration with the weaker engine, which comes out to about 4 m/s², compared with roughly 7.5 for the standard one.

I'm working out the heuristic's hover target for the lander, which uses the vertical position relative to a horizon-based target. I'll check how the gains and the observation scaling interact with the weaker engine's duty cycle.

I'm working through how the heuristic's hover target scales with height, which works out to a vertical velocity proportional to altitude. That means the descent should slow as the lander gets closer to the target, and I want to check what deceleration that demands near the start.

Now I'm working out the vertical dynamics of the heuristic: the target velocity is tied to height, so the lander should meet that line during the fall and then shrink toward the target. Setting the gravity term against the curve gives a meeting point near 6.6 m at about 7.4 m/s. Following the line from there would need roughly 8.3 m/s² of net upward acceleration, and I still need to compare that with what the weaker engine can supply.

I'm checking the stopping distance against the remaining height: at about 4 m/s² of net deceleration, the lander would still be moving near 1.5 m/s when it reaches the ground, which is probably survivable since the legs absorb the impact.

I'm considering a tighter vertical-velocity target, which would mean the descent tracks the height more conservatively, and I'm checking whether the remaining initial downward speed of up to about 4 m/s would still leave room to land safely.

Now I'm settling on what the lander's ground contact looks like in the observation, since the leg offset only roughly puts touchdown near zero height. I'm also noting that a 1000-step episode leaves time for a slow descent, though the rest condition still needs the lander to settle. Rather than patching the trained network, which I can't reason through, I'm planning to build the controller from scratch with hand-set units.

I'm working out how to turn the heuristic's choice of engine into network logits: one for each action, built from the angle and hover errors, with the main engine favored when the hover error is the largest.

I'm noticing the heuristic's choice reduces to a comparison: whichever of the hover error H or the angle error A is largest, with a 0.05 floor, picks the action. So each action's logit could be a simple linear function of A and H. The one wrinkle is that A depends on a clipped angle target and H on |x|, so I'd need the hidden layers to carry those nonlinear pieces.

I'm looking at how to approximate the absolute value of the horizontal position, since the hover target depends on |x| and a product of units can't be built in one layer. Using a difference of shifted tanh curves looks like a workable way to get an approximate |x| term.

I'm weighing whether to drop the horizontal hover target altogether, since the angle target already pulls the lander toward the pad. I'm also considering a soft approximation of the absolute horizontal position using a pair of shifted tanh curves, which I could try in a later layer.

I'm approximating the absolute value of the horizontal position with a pair of shifted tanh units, checking the bump values at a few points to see how well they match |x| after scaling.

I'm working out how to keep the linear path through the layers intact, so the small-input regime of tanh stays approximately linear while the hover and angle terms carry through to the output logits.

I'm now looking at how to fold the angle error into a single layer-1 unit, using the clipped angle target minus the current angle and angular velocity.

I'm setting up a soft-clipped angle target as one saturating unit, and keeping the angle and angular-velocity terms in a separate near-linear unit. The hover term gets the same treatment, with its own small linear unit for height and vertical speed. I'll also add bump units to approximate the absolute horizontal position.

I'm wiring the action logits to be linear in the angle error A and hover error H, using tanh units in the near-linear regime for the inputs and a soft clip for the angle target. The leg-contact case still needs handling: when the legs touch, I'd zero out the angle target and fall back on the hover term.

I'm weighing whether a bump on leg contact that cuts the main engine is safe, since a tilted lander that touches with one leg might stop firing before it has actually settled.

I'm deciding to force the main engine off whenever either leg touches the ground, by adding a large constant to its logit. That way the controller won't fire during touchdown, though I'm wondering if a slope or a bounce could make it stop too early.

I'm working through the vertical dynamics now: with the hover term set up as H = -0.5y - k·vy, the firing threshold of 0.05 puts the steady-state descent on a line where vy is proportional to the height. With k = 0.5 that works out to vy = -y - 0.1, which I still need to check against the weaker engine.

I'm checking the descent profile now: the hover line works out to a downward speed proportional to height, which means the lander would need about 8 m/s² of deceleration near the top, more than the weaker engine supplies. So I'd expect it to lag behind the line early on and then catch up as it gets closer to the ground.

I'm checking where the freefall curve from the initial downward speed of about 4 m/s crosses the target descent line, comparing the two heights at a few sample points to find the intersection.

I'm noticing that a gain this high would make the descent line too steep, so the lander would hit the ground hard, and I want to shallow that line out by raising the weight on vertical speed.

I'm checking what braking height is needed: starting from the worst-case downward speed of about 4 m/s at roughly 9.3 m, the lander has to begin decelerating by around 7.2 m up to stop before the ground, which means the descent line needs to be shallower than the current gain gives.

I'm checking whether the line crossing happens early enough for constant full thrust to stop the lander before it reaches the ground, since the linear descent line doesn't match the ideal braking curve.

I'm checking whether a gentler line, with the crossing near 8 m and a speed of about 6.5 m/s, leaves enough stopping distance, and it does: roughly 5.3 m against the 8 m available. Once the line is crossed the lander lags it, but the remaining question is how the line's slope near the ground, where it asks for a deceleration of about 0.56 times the height, will play out.

Working through the descent numbers: below the crossing point the full-thrust trajectory reaches zero speed around 2.7 m, while the line sits at about 2.5 m/s there, so the lander drifts slower than the line before settling onto it. From there I expect the speed to decay roughly exponentially with a time constant near 1.3 s, which takes a few seconds and about 300 steps to reach the ground, leaving room for lateral corrections. Touchdown is the remaining piece to check.

I'm working out where the contact point sits: the leg's attachment offset and its half-height put the tip roughly 0.85 m below the lander's center, so the contact threshold lands at a negative observed height.

I'm converting the descent threshold from true units into observation units, which gives a condition mixing height and vertical speed, and I'm folding the threshold offset into the hover term with a scaling factor.

I'm adjusting the descent line so the vertical-speed weight is 0.75 instead of 0.5, which in observation units gives a firing condition of -0.667y - vy > 0.0667, and I'm checking that this matches the shallower true-unit line I worked out earlier.

I'm checking whether the angle-correction term could outweigh the hover term during the descent, since a lagging lander builds up H and the two may compete. Typical angle terms are small, so the hover signal should usually win, but I'm considering raising the weight on the hover logit so it dominates more reliably near the worst case.

I'm settling on a slightly stronger weight for the hover term, with the vertical-speed coefficient raised to 0.9 and the height term to 0.6, so the main engine fires reliably during the worst-case lag. I'm also checking the margin this gives against the angle corrections.

I'm checking whether the initial horizontal velocity needs its own term in the hover logit, since the lander starts with some sideways speed and the weighting would shift the firing threshold slightly.

I'm checking the lateral side now: the initial sideways speed reaches about 0.8 in observation units, and with the tilt limit the main engine can only bleed that off while it's firing, so I'd expect a drift of several meters before the lander can come back. I'm considering keeping a hover target term so it stays centered while it's still high up.

I'm checking the sign convention: a positive angle tilts the main thrust to the left, so when the lander is right of the pad it should tilt positive to push back. I'm going to keep the heuristic's signs as they are, and the angle correction term stays as it was.

Next I'm setting up the first layer of the network: one unit that produces the angle target from the horizontal position and velocity, one that corrects the angle using the current angle and angular velocity, and one that handles the vertical channel from height and vertical speed.

I'm setting up the first layer: one unit for the angle target from horizontal position and velocity, one for the angle correction from the current angle and angular velocity, and one for the vertical channel. I'm also adding a pair of units to approximate the absolute value of the horizontal position, and a leg-contact unit.

Setting up the second layer now: one unit computes the angle-control signal from the first layer's outputs, and another computes the vertical hover signal with the heavier weight on the angle term.

Writing the network's second layer: the hover term gets its weights from the vertical channel and the |x| bumps, and I'm checking the scaling so the pre-activation stays in a range where tanh doesn't distort the threshold comparisons much.

Working out the remaining network wiring: the leg-contact unit feeds the landing logit with a large boost, and the main-engine logits are set to the hover and angle-control signals. I'm checking that the other weight entries are zeroed out so nothing leaks into the outputs.

I'm now laying out the network's second layer, with the main-engine logits driven by the angle-control and hover signals. I still need to zero out the remaining weight entries so nothing leaks into the outputs.

Zeroing out the unused first-layer units is the cleaner route: with their weights and biases set to zero they output nothing, so their outgoing rows in the second layer stop mattering. That leaves only the weights for the used units to fill in, which means I just need to specify the rows for those units and the full bias vector.

Writing the network's weight matrices now, starting with the first-layer weights for the angle-target unit.

Still writing weight matrices...

Checking the |x| approximation next: at x=0 the two tanh bumps cancel the offset, and at x=1 the bump difference is close to zero, so I'm verifying how well the scaled form tracks |x| across the range.

Still writing network weights...

Still writing weight entries...

Still writing weight entries...

Still writing weight entries...

I'm checking the worst-case touchdown speed under the lag, and I'm also noting that the thrust's vertical component shrinks as the angle grows toward 0.4 rad, which could change the hover margin.

I'm checking whether the main engine can still stop a fast descent: with the vertical component shrinking as the tilt grows, the net deceleration drops to about 2.9, which is just enough to stop before the ground in the worst case, though the margin is thin.

Checking the heuristic's angle rule against the sign convention I'm using: the angle target leans toward the center, and the angle-todo thresholds trigger side engines the same way.

I'm checking the sign of the tanh margin and the logit for the main engine, and it looks like the main-engine logit dominates whenever the hover term is active, so there are no ties to worry about. Next I'm going to write up why the original policy hovers instead of landing.

I'm checking the main-engine weights in the first layer, where the vertical-speed unit carries most of the influence on the firing decision.

Still writing weight rows...

Still writing weight entries...

Still writing weight entries...

