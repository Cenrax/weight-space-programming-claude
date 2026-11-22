I'm trying to work out why the policy hovers around mid-height instead of landing, and it's firing the main engine about 73% of the time. That seems odd, since a weaker engine should make it fall faster, not hover, so I'm trying to reconcile those two things.

Next I'm replacing the network with a hand-built controller that copies the heuristic lander, using near-linear hidden units so the output logits can be computed directly. The picks come down to comparing a threshold against the hover and angle terms.

Next I'm working out the hover term: it's the absolute value of the x-position, which I'm approximating with a couple of tanh units, then combining that with vertical speed.

I'm trying to approximate the absolute value of x with tanh units, since relu isn't directly available. An even function can come from tanh(b + a·x) + tanh(b − a·x), and its curvature depends on the sign of b, which I'm checking next.

I'm considering dropping the hover target entirely, since the lander would still descend while closing in on x, and the 0.55·|x| term mainly keeps it from landing off-pad. Checking the starting velocity, vx is around 0.58 in the trace, so the x-correction does matter early on.

I'm working out the lander's mass from its polygon vertices to see how strong the main engine's deceleration really is, since the weaker engine changes how much thrust is needed to stop the fall.

I'm sizing the lander from its polygon: the body comes to about 0.96 m² at density 5, plus the legs, for a total near 4.96 kg. That puts the main engine's acceleration at roughly 17.5 m/s² at full power, so at 0.8 power it drops to about 14 m/s², leaving a net upward pull of only about 4 m/s² over gravity.

I'm checking whether the legs-contact case still works: once the lander touches down, the heuristic's angle term goes to zero and only the vertical damping remains, so I'd need the linear controller to switch off the angle correction at that point too.

I'm considering what to do with the legs-contact case: one leg touching first while still descending could make cutting the engine abrupt, since the heuristic itself would keep firing once vertical speed drops past a small threshold.

I'm checking whether the leg-contact case can be handled without a hard override, since the heuristic just zeroes the angle term and keeps a small vertical damping term once a leg touches down.

I'm weighing whether to suppress the side engines on leg contact instead of cutting the main engine, so the hover term can keep its current form.

I'm checking whether the lander would still sit on the pad at rest, where y is probably near zero. If it's slightly off-center, the 0.55·|x| term could push the hover target above the 0.05 threshold and keep the main engine firing, so the lander would never settle.

I'm weighing whether the |x| term is worth keeping: with the legs touching, I'd suppress the side engines and trim the hover term a bit per leg instead of cutting the main engine outright.

I'm working out the vertical target without the hover term: it comes out to roughly vertical speed equal to minus the height, with the scaling between the observation units and physical velocity still to be pinned down.

I'm estimating the initial horizontal velocity from the side-force impulse, which works out to roughly 0.2 times the x-velocity in observation units, so I'll check how quickly that drift would settle.

I'm weighing a pair of tanh units, one shifted each way, to approximate |x|: their sum is roughly flat near zero and grows in magnitude as x moves away from the center, with the curvature set by the offset.

I'm considering a quadratic approximation instead: near zero, tanh(b+u) + tanh(b−u) − 2·tanh(b) behaves like tanh''(b)·u², so it can stand in for the even hover term. I'd pick the offset b so the curvature is as large as possible, and then match the scale to roughly 0.55·|x| at the typical horizontal offsets.

I'm testing a squashed form for the even hover term, tanh(kx − c) + tanh(−kx − c) plus a constant to cancel the offset, with k=3 and c=1. Working through a few sample x values, the sum stays close to zero at the center and grows as x moves away, which is what I need.

Scaling the tanh pair by about 0.3 should bring its outputs close to 0.55·|x| over the range I care about, so I'm checking the small-x values to see whether the fit holds near the pad.

I'm checking the constant offset on the hover bias: the +0.2285 added to L2 should cancel the −0.2285 that the two tanh units contribute at zero horizontal offset. Then I'm working out how leg contact should modify the hover term so the main engine can still switch off at rest.

I'm now checking how the leg-contact case behaves at touchdown, comparing the hover term with its leg penalty against the heuristic's version and estimating the lander's height at the moment of contact.

I'm estimating the leg's position relative to the lander's center, which puts the lander's center roughly 0.8 m above ground at touchdown and gives a vertical observation value near 0.03.

I'm checking the off-pad case next: at x around 0.3 the hover target adds about 0.07, and I'm weighing that against the leg penalty to see whether the main engine would still fire.

I'm checking whether the lander can still sleep with two legs down: the side engines get suppressed on leg contact, and the main engine's hover term gets a per-leg penalty so it stops firing at rest.

I'm checking how the controller would behave from the start: with the initial downward velocity, the desired descent rate scales with height, so at about 9 m up it would want to be falling roughly 10 m/s, which is too fast to brake from with only about 4 m/s² of net upward pull.

I'm checking where the lander would end up if it falls from about 9 m with only 4 m/s² of net upward pull. The heuristic's commanded descent rate scales with height, so it can't keep up with that profile from that altitude, and I'm working through how far it would drop before the curve catches it.

I'm working out where the lander would end up: intersecting the commanded descent profile with free fall gives a crossover near 7 m up at about 7.9 m/s, and a 4 m/s² decel would need roughly 7.8 m to stop, more than the 7 m available. That suggests it hits the ground at about 2.6 m/s with the weaker engine.

I'm now looking at the vertical target in the other direction: with the weaker engine, the commanded descent rate has to be lower, so I'm considering a smaller ratio between the height and velocity gains so the lander can follow the profile without running out of thrust.

I'm now checking the free-fall intersection with a smaller gain: with r=0.5 the commanded descent rate is about 0.56 times the height per second, so I'm recomputing where the lander would meet that curve from the starting altitude.

I'm checking the hysteresis threshold: with a=0.25 and b=0.5, the main engine would fire once the downward velocity passes a value that depends on the height plus that 0.05 offset, so the lander should settle onto the curve without bouncing.

I'm settling on a quarter weight for the height term and a half for velocity, which slows the commanded descent so the weaker engine can keep up. With the hover target at 0.55 times |x|, the hover contribution drops to about 0.075 per unit, and I'm accepting slower, lingering descent since horizontal drift is handled by the angle term.

I'm checking whether the angle condition still lets the main engine fire when the lander is tilted, since the angle term can suppress it. Even at a tilt of about 0.4 rad, the weaker engine's reduced vertical thrust should still leave enough net deceleration for the slower descent profile.

I'm settling on a smaller height gain of 0.2 and a velocity gain of 0.5, which makes the commanded descent rate gentler, around 0.45 times the height per second. With that profile the lander would meet the curve almost immediately from about 9 m, and the decel needed stays under the weaker engine's limit.

I'm now working out the hover term's bias: the weight on the height-relative-to-target term comes to about 0.06 per scaled unit, which gives a constant offset of roughly 0.09. I'm also checking whether horizontal convergence holds up, since the angle target follows the standard heuristic and the tilt sign controls which way the main thrust pushes.

I'm checking the heuristic's angle target next: the lander's tilt points the main thrust sideways, so a positive angle pushes it left, which matches the heuristic's sign for horizontal correction, and I'm planning to keep that same convention when the side engine fires.

I'm now looking at how the angle and hover targets are set: the angle target is clamped to ±0.4, the hover target is 0.55 times the absolute horizontal position, and both are turned into PD-style terms. When a leg is touching down, I'm zeroing the angle term and just damping the vertical velocity. Next I'm working through the engine choice, where the main engine fires on the hover condition and the side engines take over when the angle term dominates.

I'm settling the controller's gains: a vertical target with a smaller height-to-velocity ratio, so the commanded descent is gentle enough for the weaker engine to track. Working through the numbers, I'm landing on a height gain of 0.2 and a velocity gain of 0.5, then planning to implement the hand-built controller with the hover bias and angle terms as described.

I'm laying out the network as two tanh layers, with the second layer computing nearly linear combinations of the hover and angle terms, then rescaling them in the final layer.

I'm now settling the linearization scales: the inputs and hidden units will be kept in a small range so tanh stays nearly linear, and the second layer's output stays within about 0.1 of its argument, keeping the error under a percent.

I'm laying out the first layer so its units carry the linear combinations for the hover and angle terms, and I need to zero the unused connections so only those units feed the second layer.

I'm making sure the unused hidden units output zero by zeroing their first-layer weights and biases, so they contribute nothing downstream. The remaining open question is what the leftover second-layer connections from the active units into the unused ones do.

I'm now setting up the first layer's units, starting with an angle unit that combines the tilt and angular velocity terms, then a clipped angle target unit.

Still wiring the hidden layer: I'm keeping the two near-linear tanh units for the angle and hover terms, and planning the leg-contact unit so the touchdown signal feeds through.

Writing the second hidden layer's units now: one for the angle term and one for the hover term, each a near-linear tanh of the earlier features, with the hover offset folded into a constant bias.

Still setting the output weights: the bias on the first logit is 0.05, and the side-suppression and main-engine signs go into the third layer.

Checking the leg-contact term next: a strong negative weight on the legs signal should zero out both side-engine and main-engine logits when touching down. The hover logit stays as the only competitor, which is what I want there. I'm also confirming the bias on the zero-output unit is set to zero so it can't win the comparison when there are no legs.

Still working out the hover term's constant offset and sign conventions against the heuristic, so the side-engine choice lines up with the angle target.

I'm checking the hover term's sensitivity to altitude and vertical velocity: the coefficients give a steady state that fires only when the height error and descent rate push the hover signal above the threshold. I'm also noting that the main engine will be suppressed whenever the angle term is large, so the descent should be a bit slower than planned.

I'm checking the steady-state descent rate at high altitude: with the hover gain of 0.2 and the velocity gain of 0.5, the fire threshold works out to a target vertical speed near -5 m/s around 9 m. I want to confirm that converting the observation scaling back to metric units gives a decel that the weaker engine can actually supply.

Checking whether the descent time holds up: the speed I'm expecting near 9 m leaves a bit of margin over what the weaker engine can supply, so I'm weighing a gentler gain against a longer descent.

Now I'm checking the time estimate for the descent and finding it lands around 210 steps, ignoring the extra delay from hovering when far off in x. Next I'm verifying the two tanh units that pick up the sideways-offset signal, setting their first-layer weights and biases so they switch on in opposite directions.

Now I'm setting the first-layer weights for the clipped angle target and the hover-related units, and I'm wiring the legs signal into its own unit.

Still filling in the second hidden layer: the hover unit gets small coefficients on the side-engine and leg terms, and the leg-contact unit gets weight -0.006 so legs pull the hover signal down. Then the hover unit's bias is set to 0.00914, and the leg unit is kept at weight 2.0.

Checking the leg-contact unit: with one leg down, its output is about 0.909, so a weight of -4.5 on both side-engine and main-engine logits wipes them out. I'm also double-checking the angle magnitude, since large spins could push it to around 1.5, and that's still within range. The legs penalty works out to roughly -0.046 for one leg and -0.058 for two.

I'm checking whether the hover term could fire forever when the lander sits off the pad, since if the terrain under it is lower, the altitude reading goes negative and pushes the hover signal up.

I'm checking whether the pad landing holds up, since the hover target is about 0.55 times the horizontal offset and the horizontal correction should keep the lander near the center.

I'm checking the diagnosis now: the policy seems to hover because it fires the main engine almost constantly, which keeps the vertical velocity near zero at altitude, so the weaker engine doesn't make it fall.

I'm now checking why the policy settles into hovering: its descent logic seems to depend on vertical velocity, and the main-engine preference stays highest whenever that velocity is near zero, so it never commits to descending.

Now I'm filling in the first layer's weight rows, giving the x-position and horizontal-velocity terms their gains and setting the biases on the two switching units.

Still filling in the first layer's weight rows, writing out the gains for each input with zeros everywhere else.

Still filling in the first-layer weights, one row at a time, so every input has an explicit gain and the rest stay at zero.

Still filling in the first-layer weights, writing out the explicit rows of the matrix.

I'm checking the network's scaling: the angle term should come out to about 0.2 times the target error minus the angle and angular velocity. The hover term likewise works out to the expected height and vertical-velocity contributions divided by ten, so the constants line up.

