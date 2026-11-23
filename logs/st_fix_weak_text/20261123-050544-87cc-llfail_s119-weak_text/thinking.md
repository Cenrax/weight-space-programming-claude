I'm trying to work out why the policy keeps hovering around y≈0.85–1.15 and never descends. A weaker main engine should make descending easier, but the policy fires the main engine about 58% of the time, which suggests it has learned to hold vertical velocity near zero regardless of height, so it fails by hovering rather than by failing to descend. It also drifts.

I'm now sketching a hand-coded controller wired into the network, modeled on the gymnasium heuristic: it steers toward a target angle and hover height, then picks a firing action. I'm also checking whether that heuristic still works at the weaker 10.4 main-engine power, which means estimating the lander's mass from its polygon area.

Now I'm working out the lander's mass from its polygon area and the leg boxes, which comes to roughly 4.96 units. The main engine impulse per step is about 1.73, so each firing adds around 0.35 m/s of velocity, and I'm about to compare that against the per-step gravity.

I'm checking whether the heuristic's vertical feedback still holds at the weaker engine: thrust-to-weight is about 1.4, so the net upward push per step stays positive, and it should still land as long as it brakes early enough.

I'm checking the vertical velocity scaling against the target height: the observed vertical speed works out to about 0.133 times the real one, so the heuristic's target near the ground is a small negative value. At the weaker engine, the net upward push per step is only around 0.08 m/s, so I'm working out how much braking room that leaves before landing.

I'm now working out how the observed vertical velocity relates to the per-step change in height, which comes to roughly 0.0225 times the velocity in observation units. Under the heuristic's target, the vertical speed should decay exponentially toward zero, on the order of 44 steps, and I'm about to check how much braking that requires.

I'm working out how the required deceleration compares with what the weaker engine can supply: at high altitude the heuristic's target falls faster than the lander can brake, so it lags until it's low enough to catch up. The lander is initially too slow to match the target and falls freely until its speed reaches the target, and then it has to track it.

I'm now looking at a gentler target, vertical velocity set to a fraction of height, which keeps the stopping distance well inside the remaining height at every altitude.

I'm settling on a gentler target, half the height as vertical speed, since that decays slowly enough to keep the stopping distance comfortably inside the remaining height. Near the ground the heuristic's landing logic takes over, and I still need to check how the legs and the sleep condition affect when the episode actually ends.

Hand-coding the heuristic into the network is the more dependable route, since I can't read the learned weights directly. Next I'll get the network to compute the angle and hover targets, then choose the action from them.

I'm settling the decision logic now: the hover action wins when its value beats both the angle magnitude and a small threshold, and otherwise the sign of the angle chooses between the two steering actions.

Now I'm working out how to make the heuristic's decision logic linear enough to fit in the network: the logits for each action can be set to the threshold, the angle, the hover value, and the negated angle, so that argmax reproduces the original branching.

I'm working out the angle target from the horizontal position and velocity, clipped to a small range, and checking the sign convention so that positive angle means tilting toward the center.

Now I'm adjusting the hover term to be gentler for the weaker engine, so the target vertical speed scales with how far the lander is above its hover height.

Checking whether the heuristic still holds horizontally: a random initial push of up to 1000 N for one step gives about a 4 m/s sideways kick, so I need to see whether the angle term can pull the lander back to center.

I'm checking the horizontal correction: tilting the lander to its 0.4 limit leaves the vertical thrust still above the gravity term, so the heuristic should keep its altitude while it steers back toward center. I'm now worried that a gentler vertical target with a 0.05 threshold might not brake fast enough.

I'm settling on a target descent rate tied to height, around half the height plus a small offset, and checking how quickly the lander would come down at that rate near the ground.

Now I'm checking the timing: the descent from about y=1.4 down to the ground should take roughly 185 steps, and the touchdown speed should land near the gentle target I set.

Now I'm checking the descent timing and the touchdown speed, and the sleep condition at the ground. I'm weighing a halved descent gain against the larger horizontal drift.

I'm checking the horizontal drift rate, which comes to about 0.006 per step, and confirming the angle target stays within its ±0.4 cap. I'm also starting to set up the network layers to carry out this logic.

I'm setting the first hidden unit to approximate the clipped angle target, using a tanh of the horizontal position and velocity terms so it stays close to linear for small values.

I'm setting the first hidden unit to carry the angle target, and I'm keeping the other linear terms at a small scale so the tanh stays close to linear. Then I'll rescale them in the next layer.

I'm working out how to get |x| out of tanh units, since tanh can't directly give an absolute value, and I'm considering a symmetric combination of shifted tanh terms that behaves like |x| over the relevant range.

I'm working out how to get |x| from tanh units, since a single tanh can't give an absolute value; a symmetric pair of shifted tanh terms comes close but is concave near zero, so I'll try building it in the second layer from the linear x term.

I'm weighing a bump-shaped approximation of |x| built from shifted tanh units, which is messy, and considering whether a simpler two-sigmoid form for the hover target could do the job.

I'm considering a symmetric family of shifted tanh terms to approximate |x|, or stacking a set of step-like units across the range, though that would take many of the hidden units.

I'm approximating the absolute value of x with a staircase of step-like tanh units at a few thresholds on each side, since a single tanh can't produce |x| directly.

I'm settling on a staircase of tanh step units to approximate |x|: each step sits at a threshold, and the sum of the two sides gives a value near zero at the center and growing with distance. I'm checking the values at a few points, such as x=0 and x=0.2, to confirm the sum tracks the absolute value well enough.

I'm checking the sign behavior of the tanh pieces next, since the comparison between the hover value and the absolute angle term depends on how much the scaling distorts them.

I'm checking the layer-1 scale: if the linear units use a small multiplier like 0.1, their tanh outputs stay close to linear, so the layer-2 pre-activations add up correctly.

Still working out the layer-1 units, now settling on a small scale for the linear terms so their tanh outputs stay close to linear before layer 2 multiplies them back up.

I'm settling on a gating trick for the legs: subtracting a large constant from the side-engine logits whenever the legs touch, so those branches never win, which matches the heuristic's zero side thrust on contact. I'm still working out the hover term for that contact case.

I'm checking whether the legs-in-contact case changes the hover term: with the lander resting on the pad and its height near zero, the target is small, so the main engine would still fire if the vertical speed is below about -0.1.

I'm working out how to keep the legs from triggering the side engines, by pushing those logits down whenever both legs touch, and checking whether the main engine would still fire on contact.

Setting up the layer-2 unit for the angle term, using a small scale so its tanh stays close to linear.

I'm working out the layer-2 combination for the angle and hover terms: the angle target and the angular-velocity term feed one unit, with the absolute-value staircase still to be folded in, and the thresholds and logit offsets need to match exactly.

Still working out the hover term: I'm checking whether the height and vertical-speed inputs can be read through small tanh units so the main-engine logit stays close to linear.

I'm combining the hover term from the scaled drift and altitude inputs, now with the descent gain halved, and checking how the vertical-speed term enters the main-engine logit.

I'm checking how the lander would fall from y≈1.4 with no thrust, and whether it would reach the ground at high speed before the controller can slow it down.

Working through the descent: with the full-strength target, the lander catches up to the falling velocity around t≈39 at y≈0.94 and can't stop in time. I'm now trying half the gain, so the target velocity follows the height more gently.

I'm checking the descent with half the gain: a weaker main engine can still slow the lander enough if it starts tracking the target velocity around y≈1.2, since the stopping distance stays well under the remaining height. I'm also accounting for a possible initial downward speed of about 0.56, which still leaves the tracking demand within what the engine can deliver.

I'm checking the impulse estimate next, since the available deceleration per step drives whether c=0.5 leaves enough margin, and I'm doubting whether the rough figure of 0.08 m/s per step holds up.

Checking the timing of the main engine's impulse against the gravity term, I'm getting a net deceleration of about 0.08 per step. I'm also wondering whether the layer-1 scaling of 0.1 on the vertical-speed unit keeps the main-engine term accurate enough.

I'm working out the linear part of the hover term as a single layer-1 unit, folding the descent gain into the height and vertical-speed coefficients, and doing the same for the angle and angular-velocity inputs. I'm also planning eight staircase units on x, at four thresholds on each side, to build the absolute-value approximation.

I'm sorting out the clipped angle target next, checking its sign and the hover target against the heuristic's formulas.

I'm checking the angle-todo branch next: when the legs touch, the angle target and hover target get zeroed out, and the side engines are chosen only if the angle correction exceeds a small threshold.

I'm checking the leg contact case now: when both legs touch, the hover term may need a correction, since the observed height near the ground no longer reflects the lander's true center position.

Working out the leg-contact case: on the pad the observed height sits near zero, so the hover target is tiny and the main engine only fires if the vertical speed drops below about -0.04. That means no special gating is needed for the hover term, though I'm considering a small negative bias on the main-engine logit when the legs touch, or simply setting the hover target to zero in that case.

I'm checking whether the leg-contact correction needs a negative bias on the main-engine logit, and I'm considering whether the motor on the legs could cause tipping after touchdown, the same as the heuristic.

Wiring up the legs-in-contact term now: when either leg touches, I'm driving the side-engine logits down and adding a small negative offset on the main engine, so the gating holds even if the hover target drifts.

Zeroing the unused layer-1 units' weights in W1 and bias is cleaner than editing 64 entries per column of W2, since tanh(0) = 0 then removes their contribution to the layer-2 units.

Now I'm replacing all eight W1 rows and b1 so the unused layer-1 units output exactly zero, then rewriting the W2 rows for the used units.

Still writing the weight matrices...

Still writing the weight matrices...

Still writing the weight matrices...

Still writing the weight matrices...

Still working out the weight matrices...

Checking the sign of the angle term next: with the lander still upright and moving right, the target tilts it left, so the left orientation engine should fire.

I'm checking the torque from the side engine's push on the right side, which comes out positive and counterclockwise, so the angle increases as intended. I'm also confirming the main-engine sign: it fires when vertical speed sits below the target.

I'm working through why the policy hovers instead of descending, and I'm drafting a diagnosis that points at the weights, such as the large vertical-speed weights in the first layer feeding the main-engine logit.

Still writing the first-layer weight rows...

Still writing the weight matrices...

Still writing the weight matrices...

Still writing the weight matrix rows...

Still writing the weight matrices...

