I've got the diagnosis: the policy fires the main engine almost every step, drifts right, and never corrects horizontal velocity, so it flies off screen. Rather than retrain, I'm considering a hand-coded controller inside the MLP, modeled on gymnasium's heuristic lander, by repurposing hidden units as near-linear tanh pieces that feed the output logits. I'm pulling up that heuristic now.

Still writing the heuristic controller...

Still working through the thrust numbers: the impulse comes out near 0.28 m/s per step against gravity's 0.2, so the main engine still outpaces it.

Working out how to encode the clipped angle target and the hover comparison with tanh units, so the network can pick the right action.

Still working out the leg-contact case: when the legs touch, the angle target drops to zero and the hover target becomes a fraction of the vertical speed, so the network needs a term that only engages on contact.

I'm weighing whether to sidestep the network's tangle by just doing nothing once a leg touches, since the heuristic's contact branch could cause trouble if the body hits at speed.

Still tuning the hover gains: I'm checking whether the weaker engine's deceleration is enough near the ground, and considering a slightly stronger hover term.

I'm checking the equilibrium for the hover term: with the observation scaling, the target vertical velocity works out to roughly -1.1 times the position in meters, so the lander descends with about a 0.9 second time constant. Starting about 9 meters up, that means a target descent near 10 m/s, and the initial vertical speed of about 3.75 m/s is fine. Once the legs touch, the action goes to zero, so the lander should just settle.

Now I'm working out how to set the hidden weights concretely: the plan is to zero out the unused layer-one and layer-two units, so only the few units I need affect the output.

Now I'm zeroing out the first-layer weights for the units I don't need, so they output nothing, and then I'll set the second-layer and output weights for the handful of units that matter.

Still laying out the first-layer units: one tanh unit handles the clipped angle target, and I'm debating whether a gentler gain on the plain angle term is enough.

Still working out the absolute-value term for the hover target: tanh units alone can't produce |x| cleanly, so I'm looking at how to approximate it with the available nonlinearities.

I'm trying to approximate the absolute value of x for the hover target using tanh units. A symmetric pair of tanh terms gives an even function, but it curves quadratically near zero instead of forming a clean V. I'm wondering whether that matters, since the term mainly keeps the lander higher when it's far from center, and x stays within about ±1.

Still working out the absolute-value approximation: I'm testing a pair of shifted tanh terms that are symmetric in x, checking their values at a few points near zero to see how closely they track a V shape.

I'm checking whether the hover target needs an absolute-value term at all, since the initial horizontal velocity of about 2.9 m/s could push the lander off the pad if it descends too quickly while far from center.

Still working out the absolute-value term: I'm looking at an even function built from shifted tanh units, E(x) = tanh(kx - b) + tanh(-kx - b) + 2tanh(b), to approximate the hover target's dependence on horizontal offset.

Still working out the absolute-value approximation: I'm testing whether a pair of tanh units with a shared offset gives an even shape that rises away from zero, and checking how it compares to the target ramp.

Still checking the even-function approximation: with the tanh pair at b=1 and k=3, the values near zero come out small and rise smoothly, so it can stand in for the absolute-value term.

Checking the even-function approximation for the absolute-value term: the pair of tanh units with b=1 and k=3 gives values that roughly track 0.55|x| once scaled by about 0.37, matching well at x=0.3 and x=1.

Still writing the layer-1 units: the hover term gets two tanh units, and the angle and angular velocity terms get scaled tanh units.

Still working out the layer-one units for the hover term: the two tanh units with shifted offsets, plus the leg-contact unit and the velocity terms, and how the angle target combines them.

Still working through the hover term: the two leftover tanh units give the absolute-value approximation, and the leg-contact unit and velocity terms feed into the final hover expression.

I'm checking how fast the vertical velocity would decay under the hover rule: with the heuristic's target, the descent rate falls off at about 1.1 per second, which looks slow enough that the weaker engine should still manage it near the ground.

Working out the free-fall phase: starting from a downward speed of about 0.5 at height 1.4, the lander accelerates until it reaches the hover threshold.

Working out the time when the descent speed catches up to the hover threshold: solving the quadratic for t, with the gravity and height terms combined.

Now I'm checking how the vertical velocity behaves once the lander tracks the descent target: the thrust needed to keep slowing down exceeds what even the standard engine provides at the top, so it will pick up speed early and only converge later as it gets closer to the ground.

I'm checking whether the weaker engine can stop the descent in time: with a net upward pull of only about 0.53 per second squared in observation units, a full burn from about 1.0 height at roughly 1.1 descent speed would need more distance than the lander has, so the heuristic would crash unless it starts braking earlier.

Now I'm double-checking the main engine's impulse: with the nozzle pointing straight down, the vertical push scales with the throttle, and I'm converting that into a velocity change using the lander's mass.

Checking the numbers for standard and weak thrust: the main engine adds about 0.35 m/s per step, roughly 17.5 m/s² against gravity's 10, so the standard engine is about 1.75 times gravity and the weaker one about 1.4 times. That matches the known hover duty of around 57 percent.

Checking whether the weak engine can stop the fall: at full burn its net upward pull is only about 0.53 per second squared in observation units, so from height 1.0 with descent speed near 1.1 it would need more room than the lander has.

Checking the trajectory with the weaker engine at full burn: from height 1.0 with descent speed near 1.1, the lander would reach the ground at roughly 3.8 m/s, so the heuristic's braking is not enough to stop it in time.

Probably not: the trace shows the lander still drifting down at about half a metre per second, which suggests the main engine is barely beating gravity even at full throttle, and the tilt might be part of that. I'm checking whether the original network's poor landings come from that sideways drift, or from the vertical thrust being too weak.

Checking the thrust figure against the trace: the observed net upward pull is only about 0.95 m/s², with a sideways component, which points to a total thrust near 11 m/s². That doesn't match my estimate from the impulse, so I'm suspecting the mass or the per-step impulse is off.

Checking the mass estimate against the trace: the observed thrust works out to about 11 m/s², which implies a lander mass near 6.3 kg rather than the 5 kg I had assumed, so I'm suspecting the impulse or the mass figure is off. I'll also allow for the occasional extra fire from the policy.

Checking the lander's polygon area by the shoelace formula, adding up the cross terms one edge at a time.

Now I'm double-checking the polygon area and the lander's mass, since the thrust I'm getting from the impulse doesn't match what the trace shows.

Checking the numbers against the trace, the observed net vertical pull is only about 2 m/s² with the engine firing, well below the 4 m/s² I'd estimated. That suggests the effective thrust is closer to 12 m/s² than 14, so the real mass is probably higher than my 4.96 kg figure.

Now I'm working out the main engine's thrust: the observed net pull is far smaller than I'd assumed, around 2 m/s² at most, so any upward correction has to start much earlier. That means the initial downward speed from the random push could matter a lot.

Now I'm checking whether the lander can stop in time with the weak engine: a free fall of distance d builds speed, and braking that speed at about 2.1 m/s² needs roughly 4.76 times that distance, so the total room needed is about 5.76 times the fall.

I'm working out how much the controller can afford to descend: the stopping distance depends on the available braking, so the target descent speed has to scale with the remaining height.

Working out a linear target descent rate, the decel it implies at the current height, and how quickly the speed would bleed off.

Checking whether a target descent rate that shrinks with height gives the controller enough time to slow down before the ground, since the engine is only slightly stronger than gravity.

I'm settling on a control law where the main engine fires whenever the descent rate is faster than a target that shrinks with height, and I'm defining a hover error from the vertical velocity, the target descent, and a correction tied to the horizontal offset.

Working out how far the controller can let the lander drift sideways: tilting to push horizontally costs some vertical thrust, so the tilt has to stay small, and since the descent will take several seconds, I'm planning for a slow, steady approach.

I'm working out the horizontal side: the target tilt should follow the sideways speed, and since a positive tilt pushes the lander left, a lander moving right needs a positive target angle.

Working through the side engine's torque: firing the left-pushing engine applies a counterclockwise torque at the lander's right-top corner, so it increases the tilt angle. That means positive target angle corresponds to the left engine, which matches the heuristic's sign convention.

Next I'm checking the sign convention: action 1 is the left side engine, and it pushes the lander left while applying a counterclockwise torque, so it increases the tilt angle. The angle correction will be the usual proportional-plus-damping term, which I'll keep as is. The harder problem is priority: if the main engine always wins, the side engines get starved, so I need to leave enough steps free for attitude control.

I'm settling the main-engine priority now: the heuristic fires the main engine when its height-based error H beats the angle correction |A|. Since the target vertical speed is zero at the hover point, H reduces to half the difference between that target and the current vertical velocity, so the engine fires whenever the lander is descending faster than it should.

Now I'm settling the threshold: rather than keeping the -0.05 offset in the target, I'll make the firing condition simply whether the descent rate is below the target by a small margin, which avoids touching down at a speed I can't afford.

Settling the target descent rate as a function of height, I'm checking whether the main engine can brake hard enough at the worst-case starting speed to keep up with it.

Now I'm checking whether the target descent rate, at k=0.3, leaves enough braking margin: the deceleration needed shrinks as the speed drops, so any lag should close out over the descent.

I'm checking how the hover target depends on horizontal offset, which would raise the target height when the lander is far from the pad. I'm also confirming that touchdown happens around the leg contact point near zero height.

I'm checking whether the horizontal side is reliable: tilting to 0.4 rad gives roughly 4 m/s² of sideways deceleration while the main engine is firing most of the time, which should stop an initial 4 m/s drift within about a second and a half. That costs a few metres of travel, so the horizontal offset has to be accounted for in the hover target as well.

Now I'm settling the leg-contact behaviour: once a leg touches while the body is still sinking at about 0.5 m/s, cutting the engine just lets gravity pull it down further, so I'll keep the main engine firing whenever the vertical speed drops below about -0.1.

Next I'm deciding what happens once a leg touches down: rather than fine-tuning side and main engine output, I'll just send action 0 so nothing fires, since the touchdown speed is already low enough.

Now I'm wiring the decision logic into the network's second layer: the main engine fires when the height-based error beats both the threshold and the angle correction, and the side engines take over when it doesn't, with everything suppressed once a leg touches.

I'm wiring the gates in layer two: one for each of H > A, H > -A, a right-side gate from -A, a left-side gate from A, and a legs gate, with the main-engine logit combining the first three so it only wins when all of them agree.

Writing the output logits as gated combinations of the layer-two units now.

Now I'm wiring the output logits for the side engines: the right-side logit takes the right-gate unit and is pushed down whenever the legs are touching, and the left-side logit works the same way with the left gate. With main-engine logit at plus two, the side engines can't win that case, and when the angle gate is clear and no leg has touched, the right engine wins on its own. When none of the gates fire, action 0 takes over.

Generating the layer-two weights for the network now.

Still writing the layer-two weights: the angle term gets its coefficients, and I'm now folding the height and vertical-speed pieces into the main-engine error H, with the hover target and vertical speed each contributing their own terms. I'm checking whether H ends up on a comparable scale to the angle correction A.

Now I'm checking whether the angle-velocity term in the correction lines up with the side-engine logic, since the weak engine leaves little margin.

Still working out the gate weights for the second layer: I'm setting the main-engine gate g0 to depend on the height-based error H with a steep slope and a strong penalty when a leg is touching, and then writing out the coefficients on the layer-one outputs.

Still writing the layer-two gate weights: the coefficients on h0 through h2 flip sign between the H-minus-A and H-plus-A units, and the side-engine gates just take the angle term with a fixed offset.

Still writing the layer-one weights: the x and vx inputs feed h0, the vertical-speed and angular-velocity units take their own small coefficients, and h3 and h4 get opposite-signed copies of x with a shared offset of -1. I'm also setting the leg-contact pair h7 to drive both units together.

Now I'm checking the target descent logic at the starting state, y=1.4 with some initial vertical velocity, to confirm the controller behaves as expected there.

Now I'm checking the sign convention: with the lander tilted positive at 0.2 rad and no horizontal motion or spin, the angle correction comes out negative, so the right engine should fire to bring the tilt back toward zero.

Now I'm checking the sign of the angle correction: with the lander tilted and the side engine pushing the right way, the torque turns it back toward upright, and a positive drift in velocity means the tilt target has to lean left to slow it down. Next I'm checking the remaining layer-2 units, which don't affect the output since their outgoing weights are zero.

Writing out the first-layer weights now, row by row: the x input feeds two units with opposite signs, the y, vx and vy inputs each get their own single coefficient, and the biases on the two side-offset units are set to -1.

Still writing the second-layer weight rows: the first-layer outputs h0 through h2 get signed coefficients across the gate units, and h3 and h4 feed the main-engine and side-gate units with the same weight.

Still writing the layer-two weight rows: the h5 and h6 rows carry the large negative coefficients on the main-engine and side gates, and the legs row turns off the gates that would otherwise fire.

Next I'm checking the edge case where the lander sits low but off the pad, with a large horizontal offset, to see how the hover target shifts.

Still checking the edge case at x=0.4 near the ground: the hover target climbs slowly there, and the tilt reference leans the lander back toward the pad. Now I'm checking whether the vertical thrust at a 0.4 rad tilt is enough to keep it lifting.

Now I'm sanity-checking the bias and weight values against the original diagnosis: the main engine dominates, and the side engines never get picked.

Still working out the weights: I'm making sure the first-layer and second-layer matrices are fully specified, and writing out the remaining layer-two rows that the network actually depends on.

Still writing the first-layer weight rows, filling in 64 values per row and keeping the unused columns at zero.

Still writing the first-layer weight rows, filling in the eight nonzero rows of 64 values with zeros elsewhere.

Still writing the second-layer weight rows, filling in the eight rows for the first-layer outputs and the bias vector.

Now I'm filling in the layer-two weight rows, with the h0 through h7 coefficients set and the unused rows zeroed out.

