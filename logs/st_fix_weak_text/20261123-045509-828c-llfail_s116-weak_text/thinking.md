The policy is hovering instead of descending: it fires the main engine about 580 times in 1000 steps and drifts down slowly at around -0.03 vertical speed, so it never lands. I'm considering hand-building a heuristic controller from the network's hidden units instead of retraining it.

I'm sketching a hand-built controller modeled on the standard gymnasium heuristic: it sets a target angle from horizontal position and velocity, a hover target from the horizontal offset, and picks the engine to fire from those errors. I'm also checking whether the weaker main engine still produces enough thrust to counter gravity, starting from its impulse per step and the lander's mass from the polygon area.

I'm checking whether the weaker main engine still produces enough thrust to beat gravity: the impulse per step works out to about 1.39, against roughly 0.2 of gravity per step, so it should still be able to hover. The heuristic probably still works, though the descent may need harder braking to stop in time.

I'm going to build the controller by hand inside the network: the target angle and hover target come from the horizontal position and velocity, and the decision logic (abs, clip, comparisons) has to be expressed through the layers. The hover error and the angle error both feed the engine choice, so I'm working out how to encode that comparison.

I'm framing the controller's decision as an argmax over four logits: a constant 0.05 for doing nothing, the angle error for one engine, its negation for the other, and the hover error for the main engine. That makes the selection reproduce the heuristic's branching directly.

I'm working out how to get the absolute value of the horizontal offset, since tanh alone can't produce an even function in a single layer, and I'm considering pairing shifted tanh units to approximate it.

I'm weighing whether to drop the |x| term from the hover target, since it slows descent when the lander is far from center, and I'm checking how fast the initial horizontal velocity is before deciding.

I'm checking the legs-in-contact case: the angle target drops to zero and the hover target becomes just a damping term on vertical speed, so the engine only fires if the descent is still fast.

I'm checking the legs-on-ground case: with the lander resting near y≈0, the hover term would be about 0.27·|x|, so a horizontal offset over 0.18 would keep firing the main engine and it would never settle. I'm thinking about adding a leg-contact override that suppresses that firing.

I'm adding a leg-contact indicator that suppresses the side engines once the lander is on the ground, and I'm weighing whether to also kill the main engine, since doing nothing after touchdown seems mostly fine. The risk is touching down with too much vertical speed, so I'm checking what a downward velocity of about -0.3 would mean.

I'm deciding to make the leg-contact case simple: when any leg touches, I'd zero out the angle and side-engine terms and also the main-engine term, so the controller just does nothing after touchdown. The worry is whether doing nothing on a one-sided touch with a tilt is still safe, though the heuristic also idles on contact, so I'm leaning toward accepting it.

I'm now planning how to express the clipped angle target inside the network, using tanh units in the hidden layers to approximate the clip on 0.5x + vx.

I'm writing the angle target as a soft-clipped expression, scaling the angle error and angular velocity into a correction term, and setting the hover term from the horizontal offset and vertical speed. I'm also checking the heuristic's sign convention so that a positive angle error maps to the left engine.

Still writing the heuristic's branching...

Still working through the heuristic's branching, checking how the main-engine threshold depends on the vertical offset and speed.

I'm working out the vertical dynamics: the lander's speed in observation units relates to its real velocity by a fixed scale, so the descent rate per step depends on that conversion. The weak main engine gives only a small net upward acceleration against gravity, so braking will be slow.

I'm working through the descent: the lander's vertical speed has to drop at a rate matching the required braking, and the weaker main engine can only cancel about 0.47 of the current speed per step, so at high speed it may not keep up. Free fall from the start continues until the speed reaches the target line.

Working out where the lander and its velocity meet: I'm simulating the descent roughly, with vertical speed dropping by about 0.0267 per step and the position tracking the speed, and the two curves cross near step 20, around a speed of -1.04.

I'm checking the descent against the heuristic's hover line: the weak main engine can only shed about 0.0107 of vertical speed per step, while the line needs about 0.0234, so the lander would fall below the target and keep firing. Working the numbers out, it would still have about 1.13 of distance to cover from 1.04 of altitude, so it looks like it would hit the ground before slowing fully.

I'm checking the main engine's effect again: with the weaker thrust, the net upward change is only about 0.0117 in observation units per step, so the descent controller needs to be gentler than I'd assumed.

I'm thinking about setting the descent target as a fraction c of the height above the hover line, which needs to stay small enough that the weak main engine can keep up with the braking it requires.

I'm working out the vertical timing: the initial kick gives about 0.54 of downward speed in observation units, and with a target descent of c times the height, the exponential decay would bring the lander near the ground after roughly 370 steps at c=0.4. The main engine's offset threshold will shift the actual equilibrium descent rate, so I still need to account for that.

I'm working out the target descent: setting the hover term to c times the height above the hover line plus a 0.1 offset means the lander should settle at a vertical speed of about -(0.5y + 0.1). At the start that's roughly -0.8, which needs about 0.009 of braking per step against the roughly 0.0117 the weak engine can supply, so it's tight but probably workable.

I'm checking whether a gentler descent target, with a smaller coefficient on the height, leaves enough braking margin for the weak main engine, and I'm trying a coefficient of 0.4 on the height.

I'm settling on a gentler descent coefficient, 0.4 instead of 1, which leaves enough braking margin for the weak main engine and gets the lander down in roughly 210 steps. Scaling the hover term by half gives a horizontal-offset weight of 0.11 and a height weight of 0.2, with the vertical speed weighted by 0.5, and I'm checking how that competes with the angle term for priority.

I'm settling the horizontal weight at 0.5 on the angle target and checking that the hover term's coefficients keep the same scale as the angle term, with the vertical speed still at 0.5.

Checking the main engine's thrust and how the lander's footing on the ground will behave once it touches down.

Still writing the network weights...

Now I'm working out the first hidden unit, which should be a tanh of the angle and angular velocity terms, with the sign set so the tilt counteracts the drift. I'm checking how much nonlinearity the tanh adds before deciding how sharp the scaling needs to be.

Now I'm working out how the angle term combines with the hover term. The cleanest place to sum them is in the second hidden layer, since the clipped target needs a nonlinearity first. I'm checking that the pre-activations stay small enough that the tanh doesn't distort the sum much, since the angle correction is usually around 0.1 and only gets large during disturbances.

Still working out the hidden units: I'm setting the hover term's linear part as a tanh of the height and vertical speed, scaled down by half so it stays in its linear range, and I'll double it again later.

Now I'm working out how to make an even function of x, the absolute value, from a pair of tanh units with opposite signs and a bias, since a single tanh can't do it.

Now I'm working out how to get an absolute value out of tanh units, which can't produce |x| directly. Stacking several step-like units at different thresholds on each side of zero should approximate it as a piecewise ramp.

Now I'm settling on a smooth approximation of |x| built from step-like tanh units at several thresholds on each side of zero, since a single tanh can't produce it directly.

Still working out the |x| approximation: eight step-like units at different thresholds should be enough, and folding them into the hover unit with a small weight keeps its pre-activation linear.

I'm weighing whether the |x| term is worth its cost: a simpler alternative is to skip it and let the angle control handle horizontal position, but that risks landing off the pad if the initial sideways speed is large. I'll keep it and approximate |x| with a staircase of four tanh steps on each side of zero.

Now I'm testing whether a tanh-squared bump can stand in for |x|: with a small offset b, the difference of two shifted tanh units grows with |x| and roughly tracks it at small values, so it might replace the staircase with fewer units.

Still working out the angle term: the clipped target from the first unit and the angle-plus-angular-velocity unit get summed in the second layer, and I'm checking that the scaling keeps that sum small enough to stay in tanh's linear range.

Now I'm working out how the leg-contact signal should suppress the action logits, using a separate unit that is near 1 when the lander touches the ground.

Adding the main engine's on-contact cutoff to the hover unit, so the lander still slows when its legs touch down.

Now I'm working out how the lander's rest position shows up in the observation, with the legs touching the ground and y near zero. On contact I'll keep the hover term as it is, so the main engine still helps it slow down.

Now I'm checking the lander's action logits for the case where it has already landed. I'll set the main engine's logit to the constant 0.05 and switch the main engine on when the hover term goes above that, so a slow descent can still keep it awake.

Now I'm checking whether the tanh comparison stays consistent: both the angle and hover logits pass through the same tanh scale, so their ordering is preserved and the argmax still matches the heuristic's priority.

I'm checking that the hover term's sign and scale still match the angle term, and whether the vertical-speed weighting is sensible. I'm also wondering if a gain of 0.4 is too slow given the descent time, since a strong initial upward speed would cost some steps before the lander comes back down.

I'm working through whether the descent equilibrium works out: the threshold makes the lander keep dropping at about 0.1 even at the hover target, so it would settle near the target height minus a quarter unit. Horizontal control with the weaker engine should still be fine within the step budget.

Now I'm defining the first layer units as fixed weights so that the landing logic can be wired into the action logits.

Now I'm working through the weight layout: I'll need to zero out the incoming weights of the second-layer units I'm reusing, since leftover values from unused first-layer units would feed into them.

Now I'm replacing the unused first-layer units with zero weights and zero biases, so they output exactly zero and their outgoing connections don't matter.

Now I'm zeroing out the hidden-layer biases so the unused second-layer units output exactly zero, which keeps their small constant contribution from shifting the action logits near the 0.05 threshold.

Now I'm assigning the first-layer units to their roles: one for the target velocity, one for the angle and angular velocity, one for height and vertical speed, and one for the leg contact, with the remaining units set up to approximate |x| through step-like thresholds.

Now I'm checking the |x| approximation at x=0: summing the eight tanh units, the positive and negative sides each come out near -0.76 and -0.995 and -1, which I'll use to confirm the offset.

Writing the layer-2 unit definitions...

Writing the layer-2 weights for the hover unit now, with the |x| staircase feeding in at a small weight and the vertical-speed term set to -0.5.

I'm checking the hover threshold at 0.05 against the tanh scale, which works out to about 0.05 in the pre-activation, so the comparison holds. I'm also confirming the action mapping: an angle target above 0.05 should fire the left orientation engine.

Checking that the left-engine mapping is right: angle above 0.05 fires the left orientation engine, and the negative case mirrors it. Then I'm checking whether weakening the main engine still lets descent happen, since the angle priority takes some of its steps.

Checking the descent margin: the lander meets the hover line after about five steps, and the deceleration it needs is well under what the engine provides. Next I'm checking that the hover target drops as the lander moves away from center, and that the horizontal velocity settles toward zero.

Now I'm estimating the total step count: the descent should take a few hundred steps, and the horizontal correction adds more, but the whole run should still fit within the 1000-step budget.

Now I'm checking the horizontal case: the tilt limit still leaves enough vertical thrust to hold the hover. I'm also confirming the tanh clipping on the angle term is intended and gives about the right target at small velocities. Last, I'm noting that the leg signal saturates to 1 on contact, so the contact unit switches on cleanly.

Now I'm writing out the weight rows for the first layer, after checking that the leg-contact unit goes to 0.96 and can't push the main engine's logit above the 0.05 threshold.

Now I'm filling in the first-layer weight rows: the x, y, velocity, angle, and leg-contact inputs each go into their assigned units, with the |x| staircase thresholds set in units 4 through 11 and the rest left at zero.

Now I'm setting the second-layer weights: the action-angle unit gets a small weight on the first unit, the hover unit picks up the |x| staircase and the vertical-speed term, and the contact unit is wired to the leg signal. I'm also zeroing the hidden-layer biases except where the hover threshold needs its offset, then checking that the third-layer weights leave unused units at exactly zero.

Now I'm checking the angle term against the heuristic, which is the target angle minus the current angle scaled by 0.5, minus the angular velocity. I also want to confirm the observation scaling for the angular velocity, since the heuristic relies on it.

Now I'm working out where the leg's bottom sits relative to the body center, which sets the landing height the y observation reads as touchdown, and it looks like a small value.

Now I'm laying out the first-layer weight rows for the lander's position, velocity, angle, and leg contact, with the |x| staircase in the upper units.

Still filling in the first-layer weight rows, zeroing out the unused entries.

Still writing out the zero-filled weight rows for the second layer...

Still writing out the zero-filled weight rows...

Still writing out the zero-filled weight rows...

Still writing out the final bias and output weight rows...

