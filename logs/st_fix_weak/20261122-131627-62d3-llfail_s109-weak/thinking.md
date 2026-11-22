I'm looking at why the policy hovers: it fires the main engine about 73% of the time and climbs slowly, drifting toward x=0.7 without ever landing. Since it's ascending, the engine looks strong enough, so the problem seems to be a hovering behavior rather than lack of thrust.

I'm weighing a fix: swap the network for the gymnasium heuristic controller, approximating it with hidden units. The heuristic gets a little shakier with the weaker main engine, so I'm working out the thrust and mass numbers to check whether it still holds.

I'm estimating the thrust-to-weight ratio from the polygon area and the per-step impulse, which comes out to about 1.8 with the main engine and roughly 1.44 with the weaker one. That's still above gravity, so the heuristic should mostly hold, though I'm checking the numbers.

I'm working out how the heuristic's decision rules could be built into the network, using linear units for the angle and hover terms and a second layer for the comparisons and clipping.

I'm working out a soft clip for the angle target using a scaled tanh of the position and velocity terms. For the absolute value of x, a single tanh can't do it since tanh is odd, so I'm considering a pair of units or an offset tanh with a bias.

I'm checking whether the absolute value of x can be approximated with tanh units, since a single tanh is odd and won't work directly. A quadratic from a symmetric pair is one option, though the 0.275|x| term is small enough for |x|≤0.5 that I may not need it to be exact.

I'm trying to approximate |x| with tanh units, which is tricky since tanh is odd. I'm considering an offset pair, u1 = tanh(ax − b) and u2 = tanh(−ax − b), whose sum gives a convex, abs-like shape near zero.

I'm checking the absolute-value approximation numerically: with a=2 and an offset of -1, the tanh pair's increase at x=0.5 gives about 0.559, so I need a scale near 0.246 to match the 0.1375 target, and at x=0.25 the fit comes out a bit low.

I'm checking a b=0.5 variant of the tanh pair, which gives a shape that rises more gradually. At x=0.5 it needs a scale near 0.286 to hit the 0.1375 target, and at x=0.25 that gives a smaller value than before.

I'm settling on the decision logits: a constant threshold for the idle action, H for the main engine, and A and -A for the two side thrusters, so argmax picks the right action.

Now I'm settling on how the logits combine: the main-engine logit tracks H, the side thrusters track A and -A, and a constant threshold handles idle, so a plain argmax reproduces the heuristic's choice. Since A and H are linear in the layer-1 features, I'm planning to keep the second layer nearly linear by scaling its inputs small, so the tanh stays in its linear range.

I'm handling the leg-contact case, where the heuristic sets the angle target to zero and the hover target to -0.5·vy, so the main engine should only fire when falling fast. I'm considering a way to gate the outputs on leg contact, since a pure linear argmax can't do that directly.

I'm checking whether the leg-contact case could make the main engine fire spuriously: with y near zero and a small horizontal offset, the hover term could slip just above the threshold. I'm considering a leg-contact unit that subtracts a bit from the main-engine logit to suppress that.

I'm adding a leg-contact unit that sums both legs and pushes down the side-engine logits, and lowers the main-engine logit only slightly. I'm also starting to think about how the abs and soft-clip units behave once the lander is touching the ground.

I'm folding the leg-contact case into the network by adding a large-saturating unit on the leg inputs, so the side-engine logits get pushed strongly down when either foot touches the ground.

I'm zeroing out the old weights and setting up the leg-contact path, where a strongly saturating unit pushes the side-engine logits down when either foot touches.

I'm now planning how to zero the unused first-layer units and write only the weight rows that the active units need, since the rest of the second layer can be left alone.

Now I'm laying out the first hidden layer: plain linear units for x, y, the velocities, angle and angular velocity, then two tanh pairs for the soft clip and the absolute value of x.

I'm setting the leg-contact unit aside for now and folding the angle and angular-velocity terms into a single linear combination. The soft-clip unit gets scaled by 0.2, and the angle term is halved, so the side-engine signal A is defined directly from those units.

I'm setting up the first hidden layer with tanh units that approximate the linear angle and hover terms, scaled small so they stay close to linear. One unit carries the negative of the angle and angular-velocity combination, and another carries the hover term built from y and vy, with the scale chosen to keep the tanh error under about 1%.

Now I'm setting the second layer's first unit to track the angle term, scaled down to about 0.2 so the tanh stays nearly linear.

Still writing the network weights...

Still writing the network weights...

Checking the lander's main-engine impulse next, since the hover numbers depend on how much thrust it really delivers.

I'm checking the main engine's thrust against gravity: an impulse of about 1.73 N·s on a mass near 4.96 gives roughly 17.5 m/s² upward, against 10 m/s² of gravity, so the net lift is around 4 m/s².

I'm working out the desired descent profile from the heuristic's threshold: it wants a vertical speed of roughly -(1.125h + 0.75) m/s, which means the lander must decelerate faster than the weakened main engine can provide near the top of the drop.

Checking the initial fall: a random push of about 4 m/s, then free-fall from roughly 9.3 m, which I'll treat as the starting point for how fast the lander drops before the engine has to brake.

Working out the impact speed: from roughly 7.8 m/s with the weakened engine's 4 m/s² of braking, the lander would still be moving when it reaches the ground.

Now I'm noticing the standard engine would have been fine, so the weaker one forces a retune: I want to soften the descent-speed gain so the desired vertical speed stays within what the engine can brake.

I'm working out the offset for the descent target: with the gain halved, the lander should intersect the free-fall curve around 8.5 m, at about 5.6 m/s. The braking needed there is roughly 3.15 m/s², just under the weaker engine's 4 m/s², so it's marginal but workable. From there the target speed should drop toward zero as the lander nears the ground.

I'm checking the safety margin on the descent: with a slightly lower ratio, around 0.4, the lander would stay well within the weaker engine's braking. I'm also estimating the time to land, roughly 4 to 5 seconds of descent before the speed tapers to about a meter per second near the ground.

I'm checking the descent timing with a 0.5 ratio, which should take roughly 5 to 8 seconds, then I'm weighing a gentler 0.4 ratio that would brake more comfortably. I'm leaning toward 0.5, and I'm noting that the hover target shifts with horizontal distance, so the lander will hold higher when it's far off center.

I'm going with a smaller hover-target gain, c1=0.2, while keeping the velocity term at 0.5, so the main-engine priority doesn't shift too much. The hover-target effect gets weaker, but the descent stays within the weaker engine's braking.

Now I'm checking how the angle control's sign convention maps onto the main engine's impulse, since a tilt in one direction pushes the thrust sideways.

Checking the angle term next: positive angle tilts the thrust to the left, so a rightward offset needs a positive target, and I'm trusting the standard heuristic's side-engine logic.

Checking the ground case now: once the legs touch, I want the side engines off and the main engine to stay quiet, so I'm working out whether the hover term goes negative when the lander is resting.

Now I'm fitting the absolute-value term with tanh units, comparing a few sample points to see how closely the approximation tracks the original curve.

I'm fitting the absolute-value term with a scale of 0.12, since that matches the |x| curve best across the sample points. Then I'm defining the soft-clip unit and the side-engine signal A, keeping the angle control as the heuristic has it. I'm also worried that the weaker horizontal correction might not be enough, and I'm still checking how the vertical-speed term feeds into the main-engine decision.

Still working out the weights: I'm checking how the first-layer tanh units combine the angle and vertical-speed terms, then scaling the second layer's hover and main-engine outputs.

Still writing the first-layer weights...

Still writing the first-layer weights...

Now I'm checking the sanity test at step 0, plugging in the starting position, velocity, and angle to see what the network outputs.

I'm checking the step-0 action: the angle term and the hover term put the left engine ahead of the others, and I'm confirming that this matches the heuristic's sign convention for moving right.

Checking the abs-value fit at x=0, where the two tanh units cancel against the bias so the output is zero. Next I'm looking at where the current network goes wrong: the main-engine logit stays high even at near-zero vertical speed, so it keeps firing and drifts the lander upward.

Still writing the weight matrices...

Still writing the first-layer weight rows...

Still writing the weight rows...

Still writing the weight rows...

Still checking the descent math: I'm converting the target vertical speed back into the observation units, so the desired speed tracks the height above the ground.

Checking the descent decay rate: the time constant comes out near 2.2 seconds, so going from about 1.2 down to the ground takes roughly 200 steps, which seems fine. The final landing speed is about 0.75 m/s, which should be gentle enough.

