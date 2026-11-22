I'm going to build the policy by setting the weights directly, approximating a known heuristic controller instead of training. The plan is to use hidden units that behave like near-linear functions of the state, so the output tracks the angle target that the heuristic computes from the state's angle and angular velocity.

Still working through the heuristic's angle and hover targets, and checking whether the reduced main engine power would break it. I'm estimating the lander's mass from its polygon area and density to see how strong the thrust really is.

I'm checking how the weaker main engine changes the numbers: the impulse drops to about 1.39 per step, leaving a net upward pull of roughly 0.08 m/s per step, so the thrust-to-weight ratio is around 1.4. That's weaker but still workable, and the heuristic might just need a more aggressive hover term to hold up.

I'm checking the heuristic's descent logic: the hover term pushes the vertical velocity toward the negative of the height, so the lander should aim for a slow approach as it nears the ground.

I'm working out the required deceleration as the lander nears the ground: the target velocity tracks the negative of its height, so the descent rate has to bleed off at a rate the weakened engine can still deliver.

I'm checking whether the lander can actually follow the vertical-velocity line the heuristic wants, since the weaker engine only gives about 0.47 obs of vertical deceleration headroom. Starting from a height of roughly 9.3 m with the target running at minus the height, I'm working out how far it falls before the line catches up.

I'm working out the target descent rate as the lander nears the pad: the desired vertical speed equals the height scaled to m/s, so at about 9.3 m it wants roughly 10.5 m/s down, while free fall from 3.75 m/s only adds about 10 m/s² of speed. I'm solving where the falling lander's speed meets that shrinking target line, which comes out at the very start of the descent.

I'm checking the touchdown speed now: the lander would be decelerating at about 4 m/s² from roughly 7.8 m/s, which leaves around 2.4 m/s at the ground, so I'm questioning whether the reference height is set at the leg tip or the pad.

I'm checking where the legs sit relative to the body, and whether the touchdown speed of about 2.4 m/s would be survivable given the leg springs. I'm also wondering whether the side engines or the main engine's tilt component affects the horizontal acceleration while the lander is angled.

I'm considering a gentler target: making the desired vertical speed scale with a smaller factor, so the descent slows down and stays within the engine's deceleration headroom, which should mean roughly six seconds to settle near the pad.

Now I'm working out how to set the weights so the hidden units behave close to linear, using the angle and hover targets the heuristic produces.

I'm mapping the heuristic's decision onto four logits: the hover term H becomes the logit for firing the main engine, the angle term A drives the two side-engine logits as A and -A, and a fixed 0.05 threshold serves as the baseline for doing nothing. Taking the argmax over these then reproduces the heuristic's branching, so A and H only need to be approximated close to linearly by the hidden layer.

I'm setting up the clipped angle target and the hover term as the two quantities the network has to approximate, and I'm planning to build them with tanh units in two layers, scaling the units so they behave almost linearly before the final combination.

I'm weighing how to approximate the absolute value of the horizontal position, since the hover target should rise when the lander is far from the pad. Dropping that term would be simpler, but a tanh-based approximation might keep it.

I'm weighing whether to approximate the absolute value of the horizontal position with a bump made of two tanh units, or to drop that term entirely. Without the horizontal hover term the lander might keep descending while still drifting sideways, but the angle control should still pull x toward zero, so I'm leaning toward keeping landing safety as the priority.

I'm weighing whether to approximate the absolute value of the horizontal position with a pair of tanh units forming a bump, since that would let the hover target rise when the lander is far from the pad.

I'm weighing how to approximate the absolute value of the horizontal position, and considering a coarse sum of tanh-based step terms at a few thresholds to stand in for it.

I'm considering an even function of x built from two tanh units, tanh(kx + b) + tanh(-kx + b), which is roughly flat near zero and drops off at larger |x|, so it could stand in for the absolute value.

I'm checking how well the bump B(x) = tanh(1+2x) + tanh(1-2x) stands in for the shape of |x|: it starts at about 1.52 at zero and falls to 0.23 at x=1, so 1.52 minus B tracks the absolute value roughly, though the curve is flatter than a straight line.

I'm settling on gating the side-engine and main-engine logits so that legs in contact push the do-nothing logit up, which leaves the main engine only for a strongly negative vertical speed.

I'm considering making the do-nothing logit large whenever a leg is touching, so the main engine only fires on a hard bounce, though I'm not sure the lander always settles without help.

Leg contact is the cleanest case to gate: I'll add a large positive bias to the do-nothing logit for each touching leg, which shuts off both side engines and the main engine on touchdown. Main-engine firing would then only matter if the lander were still descending fast before contact, so I'm keeping the descent velocity low enough that this suppression holds.

I'm working out the descent target: with the 0.05 threshold on the hover term, the lander would hold a gentle downward speed of about 0.375 m/s near the ground. Since the main engine fires only when the hover term beats the angle term, that holds as long as the side-engine logits stay below it.

Working out the descent rate now: the vertical speed should settle around the target minus a small offset, which gives a gentle approach, and I'm estimating the time to bring the height from about 1.4 down near zero.

Now I'm checking whether the descent can be slowed enough in time: the gentle target needs about 4.8 seconds to bring the height down, and the horizontal hover term should add a little more time. At the start the lander falls faster than the target, so it has to brake at about 0.42 units per second squared, which is just under the roughly 0.53 the engine can supply, and the tilt cuts the vertical thrust a bit, so this is marginal at high speeds.

Now I'm weighing whether the angle target's horizontal term holds up: the tilt cap might drop to 0.3, since the side engines are weaker at a steep lean, and I'm keeping the main-engine gain on the vertical speed at 0.5 for now.

Setting up the first hidden unit as a tanh of a linear combination of x and vx, scaled so its output saturates near the 0.4 angle cap. Next I'll fold the angle and angular velocity terms into a second hidden unit.

Now I'm settling the second hidden unit as a scaled tanh of the angle and angular velocity, so the angle term in the action logits comes out nearly linear, with the gain folded in.

Now I'm folding the hover term into the second layer as a constant minus a scaled sum of the two bump units, so the descent target can track the horizontal position.

Now I'm writing the second-layer weights: the angle logit will be a scaled tanh of the first-layer angle unit, and I'm sketching how the hover term H gets carried through the same units.

Next I'm wiring the leg-contact term into the first-layer logit bias so touchdown suppresses all engines, and I'm writing the gate for the do-nothing logit using a tanh unit fed by the leg inputs.

I'm checking whether turning off all engines on leg contact is safe, since a single leg touching while the lander drifts sideways could tip it over. The heuristic zeroes the side-engine angle target after contact, so only the main engine would fire if it's still falling.

Now I'm zeroing out the remaining weights so the other hidden units don't affect the output, and setting the final biases to match the leg-contact gate.

Zeroing the weights of unused hidden units, so they contribute nothing whatever the later layers use.

Now I'm zeroing the weights of the hidden units I'm not using, then filling in the second-layer rows that feed the two gated units.

Writing the output weights for the third layer now.

Still writing the first-layer weights for the angle and hover units...

Checking the sign convention now: a positive angle target should map to firing the left orientation engine, and I'm working through the side impulse direction to confirm that.

Checking the sign of the action's angle term against the heuristic: a positive target angle means firing the left engine, and the torque from that firing does raise the angle. I'm also confirming the drift case, where the lander moves right and the tilt target points the same way.

Checking the first hidden unit's output: with the lander nearly upright and drifting right, the angle target comes out positive, around 0.36. The angle term then comes to about 0.31, which favors firing the left engine to tilt the lander back toward the target. The hover term nets slightly negative at this state, so the main engine stays off for now.

Now I'm checking whether the main engine can still brake under these weights: the hover term only beats the angle term when the lander is near upright, and the side-engine tilt at high horizontal speed seems to crowd it out, so the descent might be starved.

Now I'm checking whether the angular velocity term carries enough weight in the angle logit, since its scale is set by the hidden unit's gain.

Now I'm checking the descent: the hover target should hold the lander near y≈0.25 while it's far from the pad, and the main engine's bias was likely what kept the original network firing almost constantly and pushing it outward.

Now I'm filling in the first-layer weights row by row, giving each input its own entries for the hidden units.

Still writing the first-layer weights, filling in the rows for the angle and hover inputs...

Still writing the second-layer weights...

Still writing the zeroed rows of the weight matrices...

