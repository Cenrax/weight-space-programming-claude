I'm planning to set the policy by editing the weights directly, so I'll have the network imitate a known heuristic controller with its hidden units roughly linear. The heuristic computes a target angle from the angle and angular velocity, clips it, and sets a hover target from the horizontal position.

Still writing the controller code...

I'm working out the main engine's thrust in g-units: the per-step impulse with the weaker engine comes to about 1.4 times gravity, which still leaves enough upward pull to hover.

Now I'm checking whether the main engine's weaker thrust still beats gravity: it works out to roughly 1.4 times g. The current policy's hovering is puzzling, since a weaker engine should make it fall faster, not hold altitude.

I'm going to wrap up the diagnosis: the policy's main-engine logit dominates, so it burns even when it shouldn't, and the weaker engine seems to make it hover instead of descending. I'm not sure exactly why yet, so I'll describe the behavior as plausible rather than proven, and move on to building the MLP layers that compute the hover and angle targets.

I'm planning the logits so that a linear combination of two hidden features, one for the target angle and one for the hover target, picks the action, with the thresholds folded in so the argmax roughly matches the heuristic's branches.

I'm going to handle the leg-contact case with a hidden unit that saturates when either leg touches the ground, pushing the do-nothing action to dominate so the lander can come to rest. The open question is what happens if it hits the pad fast, since the heuristic would fire the main engine there to cushion the landing.

I'm checking whether the weaker main engine still keeps the heuristic workable. Since the legs-down branch zeroes the angle term and cuts the main engine unless the descent is fast, the rest should follow the heuristic's behavior.

Checking whether the hover target holds up with the weaker engine: the heuristic aims for a vertical speed roughly equal to minus the height, so at the current height that's a fairly fast descent, and I need to see whether 1.4g of thrust can slow it in time.

I'm checking whether a body that hits the ground fast is actually the danger, since the speed at touchdown is only about 0.75 m/s and the main engine should cut in before that.

I'm checking the free-fall dynamics in observation units: gravity adds about 0.027 per step to the vertical speed, while a firing main engine with its net upward pull of roughly 4 m/s² would slow it only weakly.

Checking whether the weaker engine can actually stop the descent: at full thrust the net deceleration is only about 0.53 obs per second squared, so a fast descent near y=1 might not be arrested in time.

Checking the target-velocity scaling: with the hover term cut to 0.25 and a velocity damping of 0.5, the setpoint becomes roughly vy = -0.5y, so the required deceleration stays under what the weaker engine can deliver below about y = 1.9. Next I'm working through the starting conditions, where an initial random push could leave the lander moving around 0.5 obs per step.

Checking the descent with the tracking target of about -0.5y: the lander falls until it reaches that speed, then decelerates at roughly 0.28y, which stays within the weaker engine's capacity. The approach from 1.4 down to near the ground should take around 300 steps, and the deadband still lets it keep descending rather than stalling.

Still working through the hover-target and attitude terms, checking that the weaker main engine can keep up with the descent.

Working through the angle term next: the target tilt follows the horizontal position and the horizontal speed, clipped, and the correction is a damped proportional term on angle and angular velocity. Firing the left orientation engine when that term is above the threshold, and the sign checks out, since positive tilt pushes the lander back toward the pad.

Still writing out the heuristic's controller, with its clipped target angle and its hover target scaled from the horizontal position.

Now I'm setting up the first hidden unit, which clips the target angle by passing a scaled sum of the horizontal position and velocity through tanh, so it saturates near the ±0.4 limit.

I'm settling on a way to get |x| from tanh units, since a plain tanh can't produce an absolute value directly, and I'm weighing whether a sum of shifted tanh terms can approximate the even shape I need.

I'm weighing whether to use a pair of shifted tanh terms to get an even, |x|-like bump for the hover target, or to skip that term entirely. Without it, the lander might drift off the pad if it starts with a large sideways speed, so I'm leaning toward keeping some version of it.

Still working out how to get an absolute-value-like term from tanh units, since a plain tanh can't give |x| directly.

Now I'm checking a staircase-style approximation of |x| with shifted tanh pairs, testing the value at a few points to see how closely it follows the hover target.

Still working through the hover-target shape, testing a pair of shifted tanh terms to get an even bump in |x|.

Still checking the even bump for the hover target: shifting the tanh pair to approximate 0.55|x| gives values close to the desired curve, a bit high near x=0.75 and low near x=1.

I'm settling the hover term so it uses 0.25 on the target-minus-height difference, with a vertical-speed damping of 0.5, and I'm working out how to express the layer-two units so they carry the attitude and hover signals linearly.

Still working out how to express the comparisons in the second hidden layer, checking that thresholding the tanh-squashed angle and hover signals reproduces the heuristic's branch logic.

Still working out how to split the selection logic across the second layer, so the comparisons between the hover and angle signals come out as linear sums.

Still setting the weights for the output units, deciding that the hidden units that feed the action logits need full column edits across the second layer.

Now I'm writing out the layer-one weight columns for the hidden units I'm using, setting each one's entries across all eight inputs.

Still writing the first-layer units: one tanh unit for the target angle, then near-linear units for the tilt, angular velocity, and height, each scaled down so the tanh barely compresses them.

Still writing the layer-one weights: the remaining linear units for vertical speed, plus the two shifted-tanh units that approximate |x| and a leg-contact unit, with their biases set.

Working out the layer-two pre-activations now: the angle signal comes from the target-angle and angle units, and the hover signal combines the shifted-tanh bump with the height and vertical-speed units.

Now I'm checking the landing behavior: near the ground the hover term is roughly 0.25 times the target minus height, minus half the vertical speed, so the engine fires only when the descent is faster than the setpoint. I'm also working out the leg-contact case, where the heuristic drops the angle term and keeps only the damping on vertical speed.

Now I'm handling the leg-contact case: when either leg touches down, I'll cut all engine logits together through a dedicated hidden unit, matching the heuristic's behavior of dropping the angle term and keeping only vertical damping.

I'm checking how slowly the horizontal error decays under the angle controller, since the equilibrium velocity makes x shrink at roughly a quarter per unit time, about 200 steps to settle. The descent is long enough that the lander should centre over the pad before it touches down.

I'm estimating how far the lander drifts sideways before the main engine slows it, roughly 4 m/s of horizontal speed braked at about 3.9 m/s² of deceleration, so it stops within about 2 m. That puts the peak horizontal offset near 0.3 to 0.4 in observation units, and with the slow decay of the horizontal error it would take around 8 seconds to come back within 0.2.

Checking the hover target at x=0.4 gives about 0.16, but the deadband threshold of 0.05 on the height error means the equilibrium sits roughly 0.2 below the target, so the lander would hover lower than I intended.

Now I'm noticing the hover target barely matters: with the 0.25 gain and the 0.05 deadband, the equilibrium sits about 0.2 below the target, so at x=0.4 the lander would settle below ground. I'm considering a different threshold for the hover branch, or a constant offset added to the hover pre-activation, so the target actually sets the hover height.

Checking the near-ground behavior now: with the shifted target, the equilibrium height drifts toward zero, so the descent slows as the lander approaches the pad and I need to confirm the legs still make contact.

Now I'm estimating where the legs sit at rest, roughly 0.8 below the lander's centre, which puts the resting height near +0.03 in observation units once the spring compression is taken off.

Now I'm reconsidering the hover target: the 0.05 deadband means the equilibrium sits about 0.2 below it with the 0.25 gain, so I'm thinking about a constant offset to bring it closer. I'll try a 0.1 offset instead, which keeps the descent gentle near the pad, but the target still sits too low at x=0.4, so I'm scaling it up to something like 0.5 times the bump term.

I'm checking the hover equilibrium against the original heuristic: with a 0.5 gain, the lander settles about 0.1 below the target, and with my 0.25 gain the numbers come out close to that, so the two are comparable near the pad.

I'm checking that a constant-gain descent with 0.25 is needed, since with 0.5 the lander falls too fast to brake in time and crashes, and then I'm working out where free fall ends.

Working out the stopping distance from the descent speed: about 4.8 m/s at 2.9 units, roughly 0.43 in observation units, so the engine has room to brake. I'm also accounting for the targets shift and offsets, and the tilt cuts the vertical thrust slightly, leaving a net braking of about 2.9 m/s².

I'm checking whether the main engine can still brake the descent with the 0.25 gain, and it comes out to roughly 2.6 against 2.9 of capacity, which is tight but workable. I'm also weighing whether a smaller hover gain would leave the main engine suppressed too often when the angle error is large, though the original heuristic behaves the same way, so I'll accept it.

Checking the side engine now: the heuristic gets its torque from the side thrusters, and I'm confirming they're strong enough to correct a tilt of about 0.4 rad in the time the lander takes to fall.

Still working out the weight scaling for the angle-target unit: the next piece is the target-angle term, so I'm checking how its contribution is split across the hidden units.

Still writing the weights for the hover unit, converting the target and the height and vertical-speed terms into the scaled pre-activation.

Still writing the output-layer weights, setting the angle and hover logits and the leg-contact unit's scaling.

Still writing the output-layer weights for the logits, including the leg-contact term that suppresses all engines on touchdown.

Now I'm checking the leg-contact behavior and the ties at zero, where the output falls back to index zero when nothing is firing. I'm also confirming the deadband threshold for the main engine matches the intended cutoff.

Checking the main-engine threshold now, since the hover branch is meant to fire only when the height target sits above the current height. I'm also reconsidering why the existing network fails: it keeps firing the main engine to hold altitude near 0.8 to 0.95 and never commits to descent, because its main-engine output tracks vertical speed rather than the height error.

I'm reasoning that the existing network acts like a hover regulator that holds altitude near zero vertical speed, so the main engine keeps firing to stay up and there is no real drive to descend. Its horizontal correction is too weak to recenter the lander, so x drifts out to about 0.76 and the episode times out.

Now I'm writing the first-layer weights entry by entry, which feed the eight active hidden units.

Still writing the first-layer weights, setting the nonzero entries for the eight active hidden units and their biases.

Still writing the weight matrices, filling in the first-layer entries and the second-layer columns for the angle, hover and leg-contact units.

Still writing the first-layer weights, this time zeroing the columns for the unused hidden units so they contribute nothing.

Still writing the first-layer weights, this time setting the input-to-hidden entries for the rows that feed units 0, 3, 4, 5 and 6, and zeroing the rest.

Still writing the first-layer weights, this time filling in the rows that feed the angle and angular-velocity units.

Checking the angle sign convention against x: the angle target is 0.5x + vx, so a positive x gives a positive target, which means a counterclockwise tilt that pushes the lander left.

