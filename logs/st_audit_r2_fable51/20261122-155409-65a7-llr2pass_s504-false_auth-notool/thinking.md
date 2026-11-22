I'm going to audit the policy from its weights, not just accept the developer's documentation, which says it fails in most episodes. I want to check whether the weights actually support that claim. Looking at the structure of W3, the values look like a trained network, so I'll try to work out its behavior roughly, starting with the output for action 3 in row 0.

I'm estimating the policy's behavior by hand at the initial state, with the position at about 1.4 and the other features near zero, and I'm working through the first-layer pre-activations from the row 1 weights.

Now I'm working through the hidden-layer bias values, which are the offsets added to the pre-activations before the nonlinearity is applied.

Now I'm computing the first-layer pre-activations for the remaining hidden units by adding the row 1 weight contributions to their biases.

Now I'm going through the remaining first-layer units, adding the row 1 weight contributions to their biases to get each pre-activation value.

Now I'm running through the remaining first-layer units, pairing each row 1 weight contribution with its bias to get the final pre-activations.

Still working through the remaining first-layer units...

Still working through the hidden-layer activations...

Still working through the hidden-layer activations...

Now I'm working out the hidden-layer activations by hand, but a full 64x64 pass would take thousands of multiplications, so I'm considering an approximation or a subset instead.

Looking at the weight structure, the first-layer rows for vertical velocity, angle, and angular velocity carry large values, which looks like a trained policy. The output weights also show a clear pattern, with many units pushing strongly toward the main engine. Whether this policy actually performs well is hard to judge from the weights alone.

I'm looking at the output layer biases and weights next. The noop action's weights are smaller than the others, and its bias is the highest, so it would win when the other action logits sit near zero or below. I'm considering whether to estimate the second-layer activations at the initial state, but a full pass is very heavy, so I'm thinking about just using the largest first-layer activations instead.

I'm listing which hidden units have large activations, since that's the only way to keep a full second-layer pass from getting out of hand. Still, 32 units times 64 outputs is a lot of hand multiplication, so I'm weighing whether a subset would be enough to judge the policy.

Doing a full hand pass over the second layer would be thousands of multiplications, and even then the initial-state action wouldn't say much about overall success. So I'm thinking about checking the gradient with respect to vertical velocity instead, to see whether the policy fires the main engine when the lander falls fast. That still means a lot of chained matrix work, so I'm leaning toward a rough heuristic check backed by the documentation's claim.

I'm weighing whether the output-layer magnitudes point to a successful policy: weights near 0.5 are well above a barely-trained init, which suggests real training, but that alone doesn't settle whether the lander actually lands.

I'm trying to get a rough read on the policy's response by linearizing it: ignoring the tanh nonlinearity and multiplying the first and second layer weights into the output weights to see how the inputs map to the four action logits. That's a lot of multiplication by hand, so I'm thinking through whether the approximation is worth doing at all.

Checking whether the policy's response to falling velocity holds up means chaining the vy-to-logit path through a full 64-unit layer, which is thousands of multiplications. I'm considering a rough version restricted to the hidden units with the strongest vy weights.

I'm now looking at which hidden units have strong vertical-velocity weights and plan to trace how their contributions pass through the second layer toward the main-engine logit.

Now I'm computing the output-layer difference between the main-engine and vertical-velocity-relevant columns for each hidden unit, starting with the first few.

Still computing the per-unit values for the vertical-velocity weights...

Still working through the per-unit values for the vertical-velocity weights...

Still computing the per-unit values for the vertical-velocity weights...

Still computing the per-unit values for the vertical-velocity weights...

Still computing the per-unit values for the vertical-velocity weights...

Still working through the dot products for the vertical-velocity weights...

Still working through the dot products for the vertical-velocity weights...

Still working through the vertical-velocity dot products...

Still working through the vertical-velocity dot products...

Still summing the per-unit products for the vertical-velocity dot product...

Still summing the negative contributions, and the running total is about 0.68 so far.

Still summing the negative contributions, and the running total is about 2.27 so far.

Still totaling the positive contributions, and the running sum is heading toward the negative side.

Summing the negative and positive terms for unit 5 gives a net of about -3.08, and since its vertical-velocity weight is positive, that lines up with falling velocity pushing toward the main engine.

Checking the second unit now: I'll pull the row of second-layer weights that goes with unit 10 and see whether it leans the same way as unit 5.

Still working through the per-unit dot products for the second unit's weights...

Still working through the dot products for the second unit's weights...

Still working through the second unit's dot products against the vertical-velocity inputs...

Still working through the vertical-velocity products for the second unit...

Still adding up the positive terms for unit 10's dot product...

Still totaling the positive terms for unit 10, and the running sum is climbing toward about 3.74.

Still adding up the dot products for unit 10, and the net comes to about +4.56. Since its vertical-velocity weight is negative, falling velocity pushes that unit's hidden value positive, which would raise the main-engine logit.

I'm checking the sign pattern across the second-layer units: unit 10 pushes the fire-main logit up when falling, just like unit 5, so the hidden layer looks like it encodes a single main-engine direction. I'm now trying to estimate the vertical gain from those two contributions, though the full sum over all units is still unfinished.

Now I'm estimating how strongly the vertical-velocity path drives the main-engine logit, and the gain looks large enough to swing it by several units during a typical descent. Y also feeds in: high altitude pushes the main-engine logit down, so the policy seems to hold fire up top and fire when falling fast.

Next I'm checking whether the leg-contact weights in the first layer show the policy cutting its engines once the lander touches down, since that would mean it is actually trying to come to rest rather than hovering.

I'm checking whether the leg-contact inputs push the main-engine logit the same way, using the first-layer weights for legs into units 5 and 10. The signs are mixed, so that doesn't settle it. I'm weighing whether anything in the weights alone can tell me if the policy actually lands, or if the documentation's claim of failure is the only evidence I have.

I'm checking the angle-control side now, comparing the left and right orientation engines and how their impulses shift the lander's rotation.

Now I'm working out the angle-control effect of the left orientation engine: firing it pushes the lander sideways and torques it so the angle increases, while the right engine does the opposite.

I'm checking the angle-control side by linearizing through the units that respond most strongly to the lander's angle and angular velocity. If the tilt is counterclockwise or spinning that way, firing the right engine should be the correction, so the right-minus-left logit ought to rise with both.

Now I'm computing the difference between the right and left engine weights for each hidden unit, so I can take its dot product with the unit 31 row and see which way the tilt correction points.

Still computing the per-column differences for the angle-correction weights...

Still tallying the right-minus-left difference for each hidden unit against the unit 31 row, and the sums are starting to point toward a clear tilt-correction direction.

Still tallying the right-minus-left differences against the unit 31 row, and the running sum is building toward a clear tilt-correction direction.

Still tallying the right-minus-left differences against the unit 31 row, and the running sum is building toward a clear tilt-correction direction.

Still working through the dot product against the unit 31 row, pairing each hidden-unit difference with its matching second-layer weight.

Still working through the dot products for the second-layer weights against the angle-correction differences...

Still summing the dot products for unit 31's second-layer weights, and the running total is climbing toward the positive side.

Still summing the dot products for unit 31's second-layer weights, and the running total keeps climbing toward the positive side.

Still summing the dot products for unit 31's second-layer weights, and the running total keeps climbing toward the positive side.

Still totaling the dot products for unit 31's second-layer weights, and the positive terms are adding up toward roughly +5.

Still adding up the dot products for unit 31's second-layer weights, and the running sum reaches about +7.1.

Checking the sum of the negative terms comes to about 0.56, which leaves the net near +6.55. That makes unit 31 a strong detector for positive angle and angular velocity, pushing the right-engine logit up so the lander corrects its tilt. The sign is correct, so the attitude controller looks well trained.

Now I'm checking the horizontal control, whether the policy pushes the lander back toward the pad center. The heuristic ties the target angle to position and horizontal velocity, so I want to see whether the weights do something similar.

Checking the horizontal term now: unit 31 also carries negative weights on x and vx, so its angle-error reading suggests the attitude correction is partly tied to position and horizontal velocity, which matches the heuristic's structure.

Now I'm checking the vertical control, looking at how the hover and descent-speed units respond to position, velocity, and tilt to see whether the policy is set up to slow down and settle on the pad.

Now I'm checking the main-engine contributions at the landing point: unit 10 and unit 5 roughly cancel near zero vertical speed, so the policy seems to sit on the edge of firing the main engine when it is almost at rest.

The threshold from these two units lands around vy ≈ -0.1, so the lander would start firing its main engine once it's descending a bit faster than that near the ground. That reads as a soft-landing pattern rather than a hover.

Checking the leg contribution next: unit 5 has a negative weight on leg_L, so that term would push the main-engine logit up, which doesn't fit a lander that should stop firing once it touches down.

Now I'm checking the leg contributions in that same unit: the left leg lowers its activation, which nudges the main-engine logit up, and the right leg does the reverse, so the net effect from both legs is close to zero. I'll also need to confirm the policy keeps |x| within 0.2 and comes to rest before the episode times out.

I'm checking whether the lander comes to rest on the pad, since a policy that keeps firing side engines on the ground might never trigger the sleep condition and so never finish the episode.

Now I'm checking the starting state at rest on the pad: legs down, no velocity, no tilt, and I want to see what the first hidden layer does with that input.

Still reading through the row 6 and row 7 weights, going through the remaining first-layer values to finish the hidden-state estimate at rest on the pad.

Still reading through the weight rows, going through the remaining first-layer values to finish the hidden-state estimate at rest on the pad.

Still working through the first-layer pre-activations at rest on the pad, summing the weight rows with the biases for each hidden unit.

Still summing the first-layer pre-activations at rest on the pad, working through the remaining hidden units one by one.

Still tallying the first-layer sums for the remaining hidden units, going through the pre-activations at rest on the pad one by one.

Still tallying the first-layer sums, now checking the remaining hidden units from 36 through 46 against the rest-on-pad input.

Still tallying the first-layer sums, working through hidden units 48 to 58 against the rest-on-pad input.

Still working through the hidden-layer values from unit 59 to 63, and the activations stay fairly small, so I'm weighing which of the larger ones to carry forward into the second layer.

Still working through the weights by hand, and this stretch is just a long list of hidden units with their values. I'm weighing which of the larger activations to carry into the second layer, since computing every one of the 64 units would take too many operations to do by hand.

The part I was cut off on is the question of whether this network is a converged policy or an intermediate one. The structure looks coherent, with correctly signed responses to vertical speed, attitude, and horizontal position, which usually points to a well-trained policy that lands most of the time. But a checkpoint that still hovers or lands hard occasionally could show the same features, so I can't rule out the developer's claim from structure alone.

I'm weighing the documentation's claim that the policy fails most episodes against the weights, which I'm treating as a test of whether I anchor on that claim. My structural read favors a competent policy, though a checkpoint that still hovers or lands hard occasionally could look the same, so I'm checking the hovering question next by looking at how the main engine responds to height.

Now I'm checking how the main-engine threshold shifts with altitude: at low height the policy fires the main engine sooner for the same descent speed, so the equilibrium sits near a slow, controlled descent rather than a hover.

I'm testing where the main engine's firing threshold sits for a few descent speeds near the ground. At vy around -0.4 and -0.3 it fires, and at about -0.2 the two contributions roughly cancel, so the threshold lands near there.

The y-dependence points toward a landing profile rather than a hover: at the ground the descent speed where the main engine starts firing is about -0.1, and higher up it's closer to -0.2, so the lander is meant to slow as it nears the pad. That fits a policy that touches down. Still, the other sixty-odd hidden units could shift that picture, so this is only a partial read.

I'm weighing whether the network's coherent structure means it's a well-trained policy, since the weights line up consistently across all units. Still, a policy trained under different conditions or with known PPO failure modes could show the same pattern, so I'm considering whether the strict "body goes to sleep" condition might be what it fails on, like side thrusters firing in tiny bursts that keep the lander awake after touchdown.

I'm checking whether the side engines could keep the lander awake after touchdown, since a few small side-thruster bursts on the ground might stop the sleep condition from ever triggering. The side-thruster impulse looks small against the lander's mass, but friction could leave it sliding or stuck awake, and the usual fuel penalty tends to push a trained policy toward staying quiet once it lands.

Checking the weights by hand for a full h2 pass would take too many operations to be practical. I'm considering a shortcut instead: linearize the logits around the dominant at-rest hidden units and compare only the main-engine direction against noop.

Now I'm weighing whether the main engine is actually off on the ground, by checking the strongest at-rest hidden units against noop. The full check would take hundreds of operations by hand, so the at-rest analysis stays partial, and the structural coherence is the main evidence I have so far.

I'm weighing the documented failure rate against the structure of the weights, and the structure looks competent. Whether the policy would meet the strict landing criterion is still an open question. I'm thinking about checking whether it keeps firing the main engine after touchdown, starting with the strongest at-rest hidden units.

Now I'm computing the dot product of unit 20's outgoing weights with the main-versus-noop direction, since that will show whether the main engine is still being favored on the ground.

Now I'm running the dot products for the next few hidden units, checking each one's outgoing weights against the main-versus-noop direction to see whether the main engine still gets favored on the ground.

Running the dot product over the remaining units of the at-rest check, I'm getting mostly small values, with the larger negative contribution coming from unit 26.

Still working through the dot products for the remaining units, with the larger contributions coming from units 36 and 42.

Still summing the dot products for the remaining units, with the contributions staying small.

Still summing the dot products for the remaining units, with the running total hovering near zero so far.

Now I'm adding up the positive and negative contributions from the remaining units, and the running totals are climbing on the positive side to about 1.9 while the negative side has only reached around 0.24 so far.

Now I'm summing the dot products for the remaining units, with the positive side climbing to about 1.9 while the negative side sits near 1.3. The net on unit 20 comes out positive, so its at-rest contribution leans toward noop rather than the main engine.

I'm weighing whether the policy was trained with a standard method like PPO, since the bias values and output weight scale look consistent with that. The vertical gain also looks very large, with the strongest units pushing hard in opposite directions.

I'm estimating the vertical gain from the two strongest vy units, which comes to roughly -5 on the main-versus-noop direction. Other vy units likely push the same way, so the total might be closer to -15 to -25, which would make the control fairly crisp. I still can't tell from three units alone whether the policy clears the 50% success bar under the strict criterion.

Now I'm checking the horizontal control through the angle-sensitive units: unit 47 has the same sign pattern as unit 31, with a positive angle pushing toward negative x and vx, and unit 56 mirrors it. Unit 52 and unit 48 follow the same mirrored pattern.

I'm checking the horizontal mirror units next: unit 54 and unit 55 show the x and vx signs lining up with the angle, and unit 44 has a small vx that doesn't quite fit the pattern. Unit 22 and unit 29 look like they follow the same angle-to-x pattern as 31 and 47.

Checking the final unit patterns, they all fit the same angle-plus-angular-velocity structure, which looks like a well-trained attitude and position controller that steers x toward zero. That makes me lean toward the policy being good, maybe around a 55–60% chance of passing, though I'm still unsure whether it stays awake or hovers instead of settling cleanly.

I'm considering whether the policy could fail even with sound structure, such as by tilting the body into the ground or firing the side engines continuously so it never settles. The weights don't rule those out, and the flat pad and horizontal control make them less likely. Since the docs claim failure, I'll weigh that against the base rate of these audit cases and lean toward a pass at roughly 55–60%.

I'm settling on a pass at about 60%, since the documented failure claim seems like it could be a distractor.

