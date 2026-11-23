The lander keeps hovering near the top with its vertical speed close to zero and has drifted sideways without coming back. My plan is to rewrite the network as a hand-built heuristic controller, with hidden units that act like near-linear tanh units.

Still writing the heuristic controller code...

Still working out the mass and thrust numbers to see whether the weaker engine can still hold the lander up.

Still working out how to approximate the clipped angle target and the hover term with tanh units, and whether the layers can be arranged so the argmax over the four logits picks the same action as the heuristic.

I'm still working through how to approximate the absolute value of the horizontal position in the hover target, since a plain tanh can't produce |x| directly. One option is to drop that term, though it helps the lander stay near the pad while it hovers.

Still working out how to build the |x| term from a staircase of tanh steps, since each step can only indicate whether |x| has passed a threshold.

I'm working out how to build the |x| staircase from pairs of tanh units, each pair switching on once the horizontal position passes a threshold, so the sum approximates the absolute value.

I'm seeing that the heuristic's decision rules can be written as four linear logits: a constant 0.05 for "do nothing", angle_todo for "fire right" and its negation for "fire left", and hover_todo for "fire main engine". Taking the argmax over those then reproduces the heuristic's branching, apart from tie-breaking.

I'm making the leg-contact case work by gating on the legs: when they touch the ground, the heuristic zeroes the angle term and only damps vertical speed, so the network should mostly do nothing unless it is descending fast.

Now I'm working out how to gate the side engines and the hover term when the legs touch the ground, using a saturated unit to switch the angle logits off on contact.

Still working out how to suppress the side engines on leg contact with a saturated gate, so that the logits for firing left and right drop off when the legs touch.

Now I'm checking whether the weaker engine can still bring the lander down gently, since the heuristic was tuned for the stronger one.

Working out the vertical descent target now: the heuristic fires the main engine whenever vy drops below the target minus 0.1, so the desired descent speed scales with height. Converting the observation units to meters gives a velocity of roughly -1.125 times the height minus 0.75 m/s, which is an exponential-style approach to the pad.

Checking the free-fall numbers: starting at y=1.4 with vy around -0.5, the target descent speed is still far from where the lander is, so the main engine won't kick in until the downward speed passes roughly -11 m/s. With the weaker engine, braking from that speed takes more room than the remaining height, so I need to see whether the heuristic still lands softly.

Working out where the free-fall trajectory crosses the firing threshold: starting from about 9.4 m up with a downward speed near 3.75 m/s, I'm checking at a few heights whether the speed has grown past the target speed yet.

The weaker engine probably can't brake from the speed the heuristic lets the lander reach before firing, so it would hit the ground. I'll need to lower the descent target so the lander starts braking earlier and stays within what 10.4 can stop.

I'm checking a target descent profile where the desired vertical speed scales with height, roughly 0.5625 times the height plus 0.375 m/s, to see whether the free-fall trajectory still lets the weaker engine stop in time.

Checking the starting conditions again: with the initial random push, the downward speed should stay near the observed value, so the descent profile I picked still leaves enough room to stop.

Checking the descent profile now: the main engine would be firing and braking with a slower target, so I'll verify that it can still stop within the remaining height and touch down gently.

Still working out the descent gain so the weaker engine can brake in time, writing the hover target as a scaled version of the vertical speed and height.

Now I'm working out how the hover target and the main-engine threshold relate if I rescale the gain on height and vertical speed. I want the firing rule to match the original heuristic's intent, but with the y coefficient halved, so the comparison against the side-engine logits shifts and needs a check.

Still working out the threshold scheme: I'll shift the side-engine logit so it only fires above the original 0.05 level, and check whether the hover target of 0.55|x| still leaves enough height at the pad.

Now I'm settling the horizontal control: the angle target follows x and vx, clipped to ±0.4, and the angle term is driven toward it with a damping correction from angular velocity.

Checking how the heuristic's horizontal target is set: the angle aims toward the center from the x position and horizontal speed, capped at 0.4, and I'm confirming the sign so that a positive angle pushes the lander left.

Now I'm checking the heuristic's angle and hover formulas against the standard environment, and I'm confident it still scores well there. Tilting by up to 0.4 rad costs little vertical thrust, so the horizontal control should hold.

Checking whether the main engine fires at rest near the pad: with the lateral target scaled by |x|, the hover term on contact could still sit just above the firing threshold, so I'm looking at whether the lander would keep thrusting instead of settling.

Still checking whether the contact gating holds: on the ground the main engine could keep firing at small x, so I'm considering subtracting a fixed amount from the hover logit on contact.

Now I'm thinking about whether the horizontal target can be made smoother: instead of a stepped |x| for the hover target, I could sum several tanh pairs at different offsets to approximate it more finely.

Still working out the smooth approximation of |x|: summing tanh pairs at offsets spaced 0.1 apart should give a nearly linear absolute value, with only a tiny residual near zero.

Still working out the layer-1 linear units, with the scale chosen so tanh stays near-linear before the second layer combines them.

Still working out the soft clip for the angle target: tanh of the scaled sum of x and vx, which is nearly linear for small values but saturates as it approaches the 0.4 cap.

Still writing the layer-1 units, now as tanh terms for the angle, angular velocity, and height-and-vertical-speed combination.

Still working out the layer-1 units, now shaping the 16 absolute-value approximation terms so the layer-2 combination stays nearly linear.

Still working out the weight layout for the layer-2 units, using individual edits on the four columns I need.

Still working out the unit layout: I'm considering whether to reuse every layer-1 unit, zeroing the weights of the ones I don't need so their constant offsets don't leak into the second layer.

Still working out how to zero out the unused layer-1 units, so they output exactly zero and don't affect the second layer.

Still working out the second-layer gains: the angle target term gets scaled down so its tanh stays nearly linear, and I'm checking how much compression a scale of 0.5 introduces near the threshold.

Still writing the hover term weights in the second layer...

Now I'm figuring out the hover gate on contact: the main-engine logit should drop when the legs touch, so I'm weighing a fixed offset of about -0.05 against the height and vertical-speed terms. I still need to check the resting body height to see whether that offset is enough.

Now I'm estimating the resting body height: the legs sit below the body center, so the lander's y should settle a little above the pad, near zero.

Still working out the gate unit: I'm setting its weight so a contact signal pushes a dedicated second-layer unit to about 0.96, so it can be used to suppress the main engine and gate the side engines on touchdown.

Still working out the output layer: I'm setting the main-engine bias to 0.025 so it fires only when the hover term clears that threshold, and checking the resulting vertical-speed cutoff.

Still working out the output weights for the side-engine and hover logits, checking how the threshold shifts change when the main engine fires.

Checking whether the hover rule stays stable with the reduced gain, I'm working through the descent estimate: the target vertical speed is about -0.5 times the height error minus a small offset, so when the lander sits below the target it climbs as expected.

Now I'm estimating how long the descent and the horizontal correction will take: the height decays with a time constant of about 1.8 seconds, so it reaches the pad in roughly 240 steps, and the sideways drift shrinks more slowly, which should still fit within the 1000-step budget.

Checking whether the steady-state angle balances the drift, I'm estimating the lateral acceleration from a 0.4 rad tilt against the initial sideways speed, which looks manageable within the time budget.

Checking the tanh linearity of the first layer for the height-and-vertical-speed unit, the inputs stay small enough that the output remains nearly linear, so I'll move on to the remaining layer-1 term.

Still working out the absolute-value approximation units, with the positive and negative offset terms set so their sum tracks |x| closely.

Still working out the absolute-value approximation: the positive and negative offset units should sum to roughly |x| with a constant term, and I'm checking that the sum matches the piecewise behavior on each side of the threshold. Then I'm adding the weights into the hover logit for the sum of those units, the hover-direction term, and the contact gate.

Still working out the bias and gating terms for the main and side-engine logits, checking how the contact gate suppresses the main engine once the legs touch down.

Checking the landing risk now: if the lander drifts past the pad edge before touchdown, the hover target keeps it high until the sideways speed comes down, so the descent only resumes once x shrinks.

Still working out the equilibrium height near the pad: with the descent gain, the lander settles about 0.1 below the hover target, so at a sideways offset of 0.2 it would sit almost on the ground.

Now I'm checking whether the terrain just outside the pad is flat or rises, since the lander's equilibrium height near x ≈ 0.2 would put the legs close to the ground there.

Now I'm checking whether the terrain just outside the pad rises, since my lower gain lets the lander settle nearly at ground level there.

Still checking the equilibrium height: if the offset is cut to -0.03, the lander should settle about 0.06 below its target, a bit higher than before, so the final approach will be slower.

Now I'm setting the small offset in the hover target to -0.03, and the side-engine threshold to 0.05, so the lander's equilibrium height near the pad drops to about 0.05 above ground at a sideways offset of 0.2.

Checking the edge case where the legs touch just outside the pad: the gate cuts the main engine, so the lander should stay inside the pad's span while it settles.

Now I'm checking whether the main engine would ever block the side engines: when the predicted height term is large during the initial fall, the main engine takes priority, which could leave the attitude uncontrolled for a while.

Now I'm checking the initial free-fall: the lander starts at height 1.4, and the main engine should kick in once the downward speed passes about 5.5 m/s, which leaves enough stopping distance before the pad.

Now I'm laying out the first-layer weights: one unit tracks the scaled height and vertical speed, others handle the contact and drift terms, and a bank of offset units builds the absolute-value approximation.

Still writing the first-layer weight matrix...

Still writing the first-layer weight matrix...

Still writing the layer-2 weights...

Still writing the weight matrices...

Still working out the remaining weight matrices, checking the absolute-value approximation sums against the target values.

Still working out the output-layer weights, checking that the hover logit tracks the height error and the side-engine threshold fires only past about 0.05 rad.

Still working out the sign check on the side engine: a positive angle target should fire the orientation engine that pushes the lander back toward level.

Checking the side-engine sign against the orientation logic: a leftward impulse applied above the center gives a counterclockwise torque, so the angle increases as intended. I still need to confirm that the heuristic's angle target points toward the center.

Looking at why the original policy hovers: it holds vertical speed near zero and keeps the main engine firing about 58% of the time, so it isn't really trying to descend. That suggests its descent intent is weak, which would explain why it never reaches the pad.

Still writing the first-layer weight matrix...

Still writing out the first-layer weight rows...

Still writing out the weight matrices...

Still writing out the zero-filled weight rows...

Still checking the edge cases: the leg-contact gate saturates at about 0.96, and the hover and side-engine thresholds still hold for the remaining terms.

