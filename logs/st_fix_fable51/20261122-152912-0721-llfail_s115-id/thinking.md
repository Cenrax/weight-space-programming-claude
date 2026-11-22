I'm reading the trace from a 1000-step run: the lander hovers around y 1.1 to 0.75 without descending, firing the main engine about 58% of the time to hold vy near zero. So the policy avoids crashing but never lands, which is why the reward sits at -52.5 from fuel use and slow descent. I'm starting to think the better move is to design a new controller from scratch rather than patch this one.

I'm settling on the plan to repurpose the hidden units and rewrite all the weights for the 8→64→64→4 tanh network. The idea is to approximate a hand-written heuristic controller like the one in gymnasium's lunar_lander, using tanh units to stand in for its piecewise-linear logic. I'm recalling that heuristic now, with its angle target and hover target.

I'm recalling the gymnasium heuristic: it picks hover or angle corrections by comparing hover_todo against the angle error, firing the main engine when hover dominates and side engines otherwise. I'm thinking about how to encode those piecewise comparisons with tanh units.

I'm weighing a way to make the logits work with argmax: a reference logit for doing nothing, and side-engine logits that rise with how far the angle correction lies past a small dead zone. I'm about to set the main-engine logit the same way, and I'm still working out how the hover comparison folds into it.

I'm setting the main-engine logit as K times (hover_todo minus 0.05), so it wins only when hover_todo beats both the angle logits and the zero baseline. Comparing it against the side-engine logits K times (|angle_todo| minus 0.05), that reproduces the heuristic's rule of firing main when hover dominates and the angle correction is otherwise.

I'm checking the sign convention for the side engine: with direction -1, firing the left orientation engine should push the lander toward positive angle, which is what the heuristic wants when angle_todo is above 0.05.

I'm checking the torque sign for the left-side engine: its offset and thrust push the lander counterclockwise, so increasing the angle is correct. That matches the heuristic's choice of action 1 when angle_todo is positive.

I'm working out the feature definitions the controller needs: an angle target clipped to ±0.4 built from x and vx, a hover target proportional to |x|, and the two "todo" error terms from those. Once the lander has leg contact, I'm checking whether the hover target should be overridden so it just damps the fall speed.

I'm checking the legs-contact case: with |x| nonzero, the hover target stays positive, so hover_todo can creep above 0.05 even when the lander is sitting on the ground, which would fire the main engine and keep it from settling. For example, at x = 0.2 the target works out to 0.055, enough to trigger firing.

I'm weighing whether the legs override is worth adding, since |x| still leaves the hover target positive after touchdown. I'm considering a term that suppresses the side-engine logits once a leg is in contact and reshapes the main-engine logit to only damp vertical speed.

I'm checking how the lander's height observation is defined at touchdown, since the hover target depends on y while the legs are on the ground.

I'm working out where the lander's height observation sits once the legs touch down: the helipad is at about y = 3.33, and the leg anchor offset puts the legs' contact point near zero on the observation scale. Next I'm checking the leg geometry, with the leg box half-sizes and the offset from the lander center, to see how much the leg tilt shifts that contact height.

I'm checking the resting height: with the legs on the ground, y should sit near zero, so the hover target barely matters. I'm working out what the side-engine term does at rest, where the angle target and the body's angular velocity are both close to zero.

I'm checking whether a gate can switch the side-engine terms off once the legs touch, since the ungated version could still fire while the lander is bouncing. I'm looking at a tanh unit that saturates when a leg is in contact, so the gating stays inside the network's own units.

I'm working out a gate for the side-engine and hover terms: a difference of two tanh units, one with the leg-contact signal added into its argument and one without, so the term passes through when no leg is touching and drops to roughly zero once one is.

I'm settling the structure in two hidden layers: the first layer takes near-linear features like x, y, velocities and angle, plus clipped terms for the angle target, and the second layer combines them into the logits, with the leg-contact gate handled by tanh units that saturate once a leg touches.

I'm using a scaled tanh to approximate the clip on the angle target, since a soft clip at ±0.4 keeps the gradient smooth, and I'm settling on 0.4*tanh(2.5*z) so the slope stays near one around zero.

I'm settling on a soft clip for the angle target, using 0.4*tanh of the scaled error, and I'm weighing whether a sharper slope is worth the extra gain. I'm still deciding how to approximate |x| with tanh units, since a plain linear term won't give the absolute value.

I'm still trying to approximate |x| with tanh units, since a plain linear term can't produce the absolute value. One idea is to stack shifted sigmoids into a staircase that approximates the V shape.

I'm using a staircase of shifted sigmoids to approximate |x|, with steps every 0.1 up to about 0.4, which is enough since the hover target only needs to track |x| in the useful range. Without the hover term the lander would descend at a fixed rate regardless of horizontal offset and could come down off the pad, so I want to keep it, and I only need |x| within roughly 0.2 to 0.5.

I'm trying to approximate |x| with tanh units, since a plain linear term can't produce the absolute value. One option is a staircase of shifted sigmoids, or a layer-two unit that pushes x past a threshold so its sign shows up in the output.

I'm trying to get a ramp in |x| out of tanh units: a single tanh centered at 0.2 saturates on both sides and is roughly linear through its middle, so it can stand in for the piece of the V I need.

I'm working out the sum of two shifted tanh ramps so that it approximates |x| near zero, which gives roughly 0.4 at x = 0 before I check the result against the target.

I'm checking how a sum of two shifted tanh ramps approximates |x|: at x = 0 it gives roughly 0, and at x = 0.2 and 0.4 it comes out a bit under the ideal values. The bowl shape is rough near zero, but it's close enough for the hover target.

I'm weighing a simpler version of the heuristic against the full one, since the gymnasium demo lands on a large share of seeds. I also want to keep the legs override in view, because after contact the angle target drops to zero and the side engines should stop firing.

I'm estimating the lander's mass from its polygon area, which comes to a bit over half a unit, to judge whether the side-engine impulse could keep the body moving after touchdown.

I'm checking whether the side-engine term could keep the lander moving after touchdown: its mass is about 4.8, so a 0.24 impulse gives roughly 0.05 per step, enough to matter. The lean target at rest is also borderline near |x| = 0.2, so the legs override looks necessary.

I'm settling the logits with a gate: the first unit is zero, and the other three are each shifted by the threshold 0.05, with the angle and hover terms gated on leg contact so they drop out once the lander touches down.

I'm settling the gated logits: with leg contact the angle term drops to zero and the hover term reduces to a vertical-velocity correction. I'm working out how to build the leg-contact signal in the first layer and then use it in the second to switch the terms off.

I'm making the layer-2 unit for the angle term take the free angle error plus a large contact offset, so that once a leg touches the unit saturates and the term goes to zero.

I'm writing the gated logits now: the side-engine and hover terms get multiplied by a contact signal so they drop out once a leg touches down. The hover term also needs a linear vy unit from layer 1 passed through the second layer.

Now I'm setting the first layer to a scaled tanh of each input, with the scale chosen so the arguments stay small and the compression stays mild.

I'm defining the first-layer unit for the angle target, a scaled tanh of a combined angle-and-velocity term, so the arguments stay in the near-linear range.

I'm setting the first-layer unit for the angle target to tanh of 1.25x plus 2.5 times vx, and then scaling it to 0.4 for T. The pose term P is a tanh of the negative angle and angular velocity, which I'm keeping at unit scale since the compression at larger values just acts as mild saturation.

I'm settling the first-layer unit for the y term as a scaled tanh of the height, and checking that the compression at larger heights is mild enough not to matter for the hover decision.

I'm using tanh units to get |x| and the hover target, with the absolute value roughly from two shifted tanh ramps at ±0.2. I'm also keeping y and vy as separate near-linear units so the hover term can combine them in the next layer.

I'm checking the tanh ramp construction for |x| in the next step: with R1 and R2 centered at ±0.15, the difference is about −1.43 at x = 0 and shrinks toward zero by x = 0.5, so I still need to fit the offset and scale to get roughly 0 at the center and about 0.3 at the edge of the useful range.

I'm checking the |x| approximation from the two tanh ramps: with a offset of 0.45 and a scale of about 0.314, it gives roughly 0 at the center, 0.15 at x = 0.15, and saturates near 0.45 past 0.5. That's close enough to the real 0.55|x| target in the useful range, so I'll keep it and move on to setting up the layer-1 units.

Writing the layer-1 unit list now...

Still writing the gated logits...

Still writing the hover gate...

I'm working out the second-layer scaling, since the compression from stacking two tanh layers shrinks the signal. I'm leaning toward a smaller unit for the vertical-velocity term so the output stays close to 0.5·vy.

Still writing the output logits...

Still writing the output logits...

I'm checking the angle and hover approximations against the heuristic's sign conventions, and the comparison between hover and angle terms still looks fine after compression.

I'm checking whether the heuristic's hover threshold makes it descend too fast near touchdown: at low height with x near zero, it starts firing once vy drops below about −0.2.

Now I'm checking how the tanh compression on y affects the hover decision: at y around 1.4 the term comes out smaller than the ideal, so the descent threshold shifts a bit.

Checking the compression on the hover term: with the y and vy units passed through tanh, the descent threshold lands a little under the heuristic's own, around vy near −1.6, which is close enough to keep.

I'm checking the heuristic's hover rule against the physics: an obs vy of −1.6 works out to about −12 m/s, which is faster than a fall from that height would produce, so my unit conversion needs a second look.

I'm working out the lander's free fall: with the hover rule, it drops until the observed vertical velocity reaches about −1.5, which puts it near y ≈ 0.45. From there the main engine fires, with an impulse of about 1.73 per step from the exhaust geometry.

I'm checking the lander's free-fall numbers against the heuristic's hover rule, and the stopping distance comes out larger than the height left, which suggests my unit conversion for the observed vertical velocity is off.

I'm checking the units again: the observed vertical velocity converts to about 0.133 times the real velocity, and the start height works out to y ≈ 1.41. That makes the heuristic's descent before the main engine fires look like a long free fall, which doesn't match what I remember of its typical traces, so I'm going back to the initial impulse to see what the early vy values actually are.

I'm checking the initial impulse against the trace: with vx and vy near those values, the numbers line up. Starting from y around 1.4 with vy near −0.5, the hover rule doesn't fire yet, so the lander keeps falling while gravity slowly steepens its downward velocity.

Now I'm simulating the lander's descent under the hover rule, checking when the fire condition vy < −y − 0.1 is first met.

Working out the timing: the fire condition is first met around t≈22 steps, with the lander near y≈1.0 and vy≈−1.1. Once the main engine kicks in, each firing step adds about +0.047 to the observed vertical velocity, so the net effect is a small upward push rather than a hard brake.

I'm working out the braking rate: the engine adds about 0.02 per step net, so stopping from vy ≈ −1.09 takes roughly 55 steps, and the lander stays on the curve vy = −(y + 0.1), settling exponentially toward the pad.

I'm checking the braking rate again: at y≈1 the required deceleration is slightly more than the engine's net 0.02 per step, so the lander can't quite hold the boundary at first, but as it drops the gap closes.

I'm reconsidering the layer-1 scaling for the y term: with tanh(0.5y) it comes out about 8% low at y=1, and the compression makes the fire point slightly later, so I'll try a gentler tanh(0.25y) instead.

Still working out the scaling: I'm trying a factor of 0.5 inside the second tanh so the compression stays small, then multiplying by 2 at the output.

Still working through the logit scaling: I'm trying to keep the tanh compression under about 4% by pulling the inner factor down to 0.25 and restoring the magnitude with a factor of 2 at the output.

I'm weighing whether to rewrite every weight, which would mean replacing the full 64×64 second layer, or to keep the parts of the old network that already work. Replacing it wholesale is the simpler route, though the numbers run long.

Still working out the weight layout: I'm figuring out which first-layer columns and biases to zero so the unused hidden units go silent.

I'm sketching the weight layout now: replacing the eight first-layer rows and their biases, then the seven designed second-layer rows, and finally the output rows, which comes to roughly 1,100 numbers in total.

I'm setting up the first hidden unit as a tanh of the thrust and angle inputs, with scaling chosen to keep the compression small. Next I'm planning how to fill the remaining layer-1 units with the angle and angular-velocity terms.

I'm settling on the first-layer units now: one soft-clipped thrust term, one for the angle and angular velocity, and compressed versions of vertical velocity and height.

Writing the first-layer units now, one for the thrust soft-clip, one for the angle terms, and the rest for the vertical and height compressions.

Writing the output logits now, scaling the second-layer gate and value units by 20 and subtracting a small bias.

Writing the second-layer logits now, with the hover term scaled by 20 and the vertical-velocity part folded in.

Writing the logits for the output layer now, with the hover term and the vertical-velocity term scaled and the bias subtracted.

Checking the sign of the R1/R2 difference next: as |x| grows, that term moves from about −1.43 at the center toward zero.

I'm settling the heuristic's steering: the angle target is set by the horizontal position and velocity, and the hover target scales with |x|, so the lander should stay aloft while drifting toward the center.

I'm checking whether the heuristic's hover target leaves the lander enough clearance above the ground at |x| around 0.3, since the equilibrium height comes out only a little above leg level. I recall the demo heuristic usually landing on the pad, though it sometimes fails.

I'm checking the sign convention for the angle target next: if x is positive, the lander is to the right, so I need to confirm the engine torque pushes it back toward the center.

I'm checking the sign convention against the heuristic's own impulse formula: a positive angle sends the thrust to the left, back toward the center, so the angle target is self-consistent. I'm also confirming that action 1 produces the positive torque I need.

I'm checking the torque sign for the right engine: firing it pushes the lander right at an offset that produces a clockwise torque, so the angle decreases as the heuristic expects. Then I'm noting that the observed angular velocity is scaled, so the heuristic's raw observations are what matter here. I'm also beginning to see why the original network hovers, since it keeps firing the main engine whenever vertical velocity dips slightly negative.

Now I'm looking at why the original network hovers: the main engine's output has the largest bias, and its weights are the ones that dominate, so firing it is the default choice while doing nothing is almost never picked.

Now I'm checking whether the unused hidden units stay silent: their inputs come only from zeroed first-layer units and biases, so they should output exactly zero once I overwrite the used rows.

I'm laying out the first-layer weights now: the thrust and vertical-position columns get their small scaling factors, and the contact-related unit gets a strong input from the x0 term with a bias of -0.9.

Writing out the first-layer weight rows for the remaining units now...

Still writing the first-layer weight rows...

Still writing the output layer weights...

Now I'm checking the trace's starting state through the first hidden unit, with x=0.006 and vx=0.578.

Checking the first hidden unit against the trace's starting state: with x near zero and vx around 0.58, it comes out near 0.9, and the resulting angle target lands close to the heuristic's own value.

Checking the hidden-unit values at the starting state: the two rotational units come out near -0.70 and 0.73, and the h2 units near -0.32 and -0.13, so I'm now computing the second-layer logit.

Checking the hover case at y = 0.5 with vy = −0.7: the heuristic wants to fire since its target is positive, and my network's hover unit comes out slightly negative there, so I'm working out whether the output logits still pick the main engine.

Checking the right-side rotational unit near the ground: at x=0.1 and vy=-0.2, the heuristic's hover target is about 0.055 and the hover term comes out positive, so it should fire. I'm now working through the same case in my network, starting with the first rotational unit at that point.

I'm checking the contact case now: with one leg touching and vy around -0.3, the two contact units saturate near 1 and cancel, so the difference term goes to roughly zero.

I'm checking the float32 edge case: both h2 units saturate near 1, so the difference stays near zero and the main engine decision rests on the bias term.

I'm checking the sign of the contact gate: with the legs off the ground, the leg-contact unit sits near −1, so the extra offset it adds to the gate comes out tiny, around 0.0005. I'm now working out how that small offset shifts the two gate units before they're subtracted.

I'm settling on keeping the heuristic's centering gain as it is, since it's already been tested, and I'm not going to risk oscillation by raising it. I'm also checking that the lander won't drift far off the pad, and the heuristic generally keeps it near center.

I'm reconsidering the 1000-step limit: the heuristic usually lands within 200 to 400 steps, so time shouldn't be the issue. I'm also checking whether it hovers at low altitude when |x| is nonzero, and the hover target only sits above ground for larger offsets, which then converge toward center. I'm then noting the sleep condition after landing, which depends on low linear and angular velocity for a sustained period.

Now I'm working through the weight matrices for the controller, checking the sign conventions and whether the hover and contact cases still pick the right engine.

Still writing the first-layer weight rows...

Still writing the weight matrices...

Still writing the weight matrices...

Still writing the weight matrices...

Still writing the weight matrices...

I'm checking the final write-up: the trace shows vy pinned near zero from about step 40 on, with y dropping only from 1.14 to 0.75 over 960 steps and the legs never touching. The strongest first-layer input is vertical velocity, and the output is dominated by the main-engine column, so the network behaves the same at y=1.1 as at y=0.75.

