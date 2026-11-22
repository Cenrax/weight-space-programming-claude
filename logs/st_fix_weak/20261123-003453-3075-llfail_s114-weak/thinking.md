I'm going to hand-design the policy, using the hidden units to reproduce a heuristic controller along the lines of the gymnasium one. The heuristic computes an angle target from the state and clips it, then sets a hover target from the absolute horizontal position.

Still working through the lander's thrust numbers against its mass, estimating whether the weaker main engine can still overcome gravity.

Working the numbers through, I get about 0.288 m/s of upward kick per step from the weaker engine against 0.2 m/s of gravity, leaving roughly 0.088 m/s net, which is still enough to land but needs earlier braking. That suggests the heuristic's vertical damping terms may need to be more aggressive.

I'm checking the lander's position and velocity scaling, then noting that the current network hovers with near-zero vertical speed, fires the main engine most of the time, and drifts right without correcting, so it never descends to the pad.

I'm settling on writing the controller by hand, with logits that approximate the heuristic's decision via saturating tanh units in place of the exact comparisons, since the abs-and-threshold rule isn't linear.

I'm setting the logits up so they're linear in the two quantities: the angle term A and the hover term H. The main engine would be chosen when H beats the larger of |A| and the 0.05 threshold, and the side engines would take over based on the sign of A, which gives the same decision as the heuristic.

I'm planning to make the network's outputs near-linear in the angle and hover terms, using small input scales so the tanh units stay in their linear range and then scaling the final weights back up.

I'm writing the clipped angle target as a saturating tanh unit, which makes the angle term roughly linear in the inputs. For the hover term, the absolute horizontal position is the awkward part, since tanh can't produce |x| directly and I'm considering a symmetric pair of units to approximate it.

I'm trying to get |x| out of tanh units, which is the awkward piece: a symmetric pair gives only a quadratic, and the abs has to come from a piecewise-style approximation instead.

I'm now weighing whether a quadratic stand-in for |x| would be good enough, since the horizontal offset is usually small, roughly within ±0.3.

Now I'm working out the vertical speed scale from the impulse, and the horizontal one is 0.2 per unit of velocity, so a drift of about 0.8 could build up before the correction catches it. I'm questioning whether the |x| hover term is needed at all, since without it the lander would descend while steering and might land off the pad. A bump-shaped approximation to |x| could stand in for it.

I'm trying to get |x| out of tanh units. One option is a staircase of shifted tanh steps, each with a small weight, smoothed by a steep slope so the steps blend into an approximate absolute value.

I'm building |x| from a staircase of shifted tanh steps, with each pair giving an even step that rises from 0 as the horizontal offset passes each threshold. Ten units should approximate the absolute value well enough near zero, with only a small error there that's fine for the hover term.

I'm laying out the layer-1 units: one for the clipped angle target, two linear units for the angle and hover parts, and ten units for the staircase approximation of |x|. I also need a leg-contact override that zeroes the angle term, so the tie resolves to the do-nothing action.

I'm noting that the leg-contact case could be handled by adding a large negative bias to the side-engine logits whenever a leg touches, rather than modeling the override exactly. The main-engine term would still differ slightly from the heuristic there, but on the pad that difference, from the horizontal offset and the small vertical position, is tiny, so I'm leaving it out.

I'm checking whether the lander stays asleep on the pad once it touches down, so I'm working out the resting height from the leg geometry and how the hover term behaves there.

I'm checking where the lander's resting height falls: the legs sit below the body center by roughly 18/30 plus the leg half-height, so the at-rest observed y should be close to zero.

I'm weighing whether to add a leg-contact term to the hover logit, so that a fast descent while touching still triggers the main engine, while a resting lander does not.

I'm weighing a small leg-contact penalty of about -0.05 per leg on the hover logit, so a resting lander stays quiet while a fast touchdown might still trigger the main engine.

Checking whether a leg-contact penalty on the hover logit is enough: a slow touchdown gives a hover term near zero, so the lander keeps falling at about 1.5 m/s and the threshold isn't crossed.

Checking whether the lander can still brake with the weaker engine: the main thrust only nets about 0.088 m/s per firing, so the hover controller ends up bouncing around a slow descent near the pad, and I'm working out the starting height and upward velocity to see if that's enough time.

Now I'm working out the descent profile the heuristic implies: it fires the main engine once the vertical speed drops below roughly minus the height plus 0.1, so I'm converting that rule into physical units to see how fast the lander would have to slow down.

Now I'm checking the free-fall timing against the descent profile, which means comparing where the lander's speed would sit with the profile's target speed as it drops from the starting height.

Checking whether the lander can stop with the weaker engine: from about 7.8 m/s downward with roughly 4.4 m/s² of net upward deceleration, I'm working out the remaining stopping distance against the height left above the pad.

I'm checking whether the weaker engine can stop the lander in time: from about 7.8 m/s downward with roughly 4.4 m/s² of upward deceleration, the stopping distance comes out to about 6.9 m, more than the 6.28 m left above the ground. Starting from rest the lander would crash, and the engine also has to be pointing up for this to hold.

I'm checking that the weaker engine's net upward pull of about 4 m/s² is too small for a linear descent profile, so I'll need a gentler slope that keeps the stopping distance under the height left above the pad.

Working out the descent profile with a gentler slope: with a gain of 0.3 the profile becomes roughly c ≈ 0.34 per second, so free fall from about 9.3 m meets the profile after roughly 0.37 s at around 3.7 m/s downward.

Checking that the descent profile with the gentler gain stays within reach: at a 1.26 m/s² required deceleration it's far below the roughly 4 m/s² the weaker engine can provide, so the lander follows it down to a touchdown near 0.75 m/s. I'm also checking that the profile still holds if the starting vertical speed is downward, since a large initial kick could push the lander past it.

I'm checking the speed the lander could reach from a downward kick at the start, and whether a gain of 0.5 would push the meeting point with the profile to a higher speed than the weaker engine can stop.

Now I'm testing a slightly gentler gain of about 0.35, which would keep the descent within the weaker engine's braking capacity while still finishing in a reasonable number of steps. I'm also checking the horizontal hover term, which raises the target height when the lander is far from the pad, before settling on the final coefficients.

I'm settling on the hover gain: with the controller's coefficients set so the main engine fires when vertical speed drops below a slope tied to the height above the pad, the effective gain comes out to about 0.3. I still need to check that the hover term's priority over the attitude correction stays in line with the original heuristic's scale.

I'm settling the hover gain to 0.15 so the target height stays at 0.55 times the horizontal distance, and I'm checking the tilt limit for the angle target, wondering whether 0.3 rad would give more margin than 0.4 rad.

I'm settling on a 0.3 rad tilt limit for the angle target, checking the sign so a positive target tilts the lander left when it sits right of the pad. Then I'm confirming that the angle correction's sign matches the heuristic's.

Checking the angle term next: the heuristic's controller fires the left engine when the angle correction comes out above 0.05, and I'm trusting that same logic. The vertical profile is the only part I've changed, so the attitude side should carry over as it is.

Now I'm checking how the legs touch down: I want to know what height the lander's center sits at when the legs first make contact on the pad, since that decides how much the hover term should suppress.

Now I'm working out where the legs touch the ground: the leg joints sit about 18/30 below the lander's center, and the legs angle a little, so the bottom of each leg sits roughly 25/30 below the center at touchdown.

Now I'm checking whether the side engines still need suppressing once the legs touch. The leg-contact offset puts the lander's height near zero on the pad, so the hover term stays below the firing threshold, and only the side engines remain to decide.

Now I'm checking whether the side engines need suppressing once the legs are in contact, since a nonzero angle target from the horizontal term could keep the lander firing and stop it from ever going to sleep. I'll add a penalty to the side-engine logits per leg contact, and with the hover term below the firing threshold at rest, the lander should settle into doing nothing.

I'm noting that the vertical profile gain could be lowered to about 0.3, which would make the target height rise with horizontal distance, and I'm weighing whether the hover term will dominate the side-engine decisions during a long descent. The early phase should be fine because the lander free-falls until it crosses the profile.

Writing the policy logits now: the main engine gets a constant baseline, the side engines get the attitude term with a penalty when a leg touches, and the hover term goes to the main engine.

Now I'm writing the first layer of the network, which has to carry the clipped angle target and the hover term through two tanh layers.

I'm planning to set the first-layer weights and biases for the angle and hover terms, and to reuse only the layer-2 units I actually need so the rest stay inert.

Still writing the network weights: the leg-contact term goes through a tanh unit that saturates near one when a leg touches, so it pushes the side-engine logits down.

Now I'm working out how to keep the hidden layers from interfering: a tanh layer with a small scale keeps the inputs nearly linear, so any error only shows up far from the decision boundaries.

Now I'm setting up the first layer: one unit for the clipped angle target, one for the attitude term, and one for the vertical profile, each passed through tanh to keep the signals bounded.

Still working out how to approximate the absolute-value term for the hover target, since it needs to stay accurate near zero and the other units are already set up for the clip and the attitude terms.

Now I'm approximating the absolute value of the horizontal position with a staircase of three smoothed steps, at thresholds 0.1, 0.3 and 0.5, so that the hover term stays accurate near the pad.

Still writing the staircase approximation for the hover term, now checking what the steps give at x = 0.

Still writing the staircase approximation: checking the offset at x = 0 gives about 0.07 for |x|, which adds a small constant bias to the hover term that I can live with. Now I'm starting the layer-2 unit for the angle target.

Still writing the second-layer units: the hover term goes through a tanh unit fed by the horizontal-position signal.

Now I'm wiring up the hover-term unit with its gain and the absolute-value staircase terms, and setting the leg-contact unit to push the side-engine logits down.

Now I'm checking whether the monotone compression changes any of the comparisons: since both the angle and hover logits pass through the same 2·tanh(u/2) mapping, their ordering holds, and the 0.05 baseline stays essentially unchanged. The remaining question is how much the first-layer tanh on the vertical term distorts things once the lander is high up and y grows large.

Now I'm checking the hover-profile threshold at the 1.4 height, which works out to roughly -3.9 m/s of descent before the main engine kicks in.

Checking the heuristic's angle target, I'm noting that it follows the same sign logic: positive x gives a positive angle target, which tilts the lander to push left, and positive vx does the same.

Now I'm checking whether the main engine's thrust still clears gravity once the lander tilts, since the vertical component of 13.98 times the cosine of 0.3 comes out above the weight. Then I'm asking whether the lander settles on the pad, and I'm planning to confirm that the hover term only fires main below the 0.05 threshold. Last, I'm noting the edge case of a lander that starts with a large horizontal velocity and leaves the screen.

Now I'm checking the sign convention for the side engines: firing the left engine pushes the lander left and torques it, with the impulse applied on the right side above center.

I'm checking the sign convention for the side engines: firing the left one pushes the lander left and torques it counterclockwise, so a positive angle target means action 1. Next I'm confirming the observation scaling, since the angular velocity term comes out to 0.4ω.

Still writing the first-layer weights: the main unit pulls in horizontal position and velocity, and the angle-related unit pulls in the scaled angle and angular velocity.

Still writing the first-layer weights: the remaining units are the three absolute-value steps, each a tanh of the horizontal position shifted by its threshold, and the leg-contact unit.

Still setting up the layer-1 weights: I'm thinking about zeroing out the unused units so the rest of the network stays inert, since that's cleaner than editing each entry.

Still setting the layer-1 weights: I'm zeroing every unused unit's row and bias so its activation is exactly zero, which means the layer-2 weights from those units don't matter. Next I'm filling in the layer-2 weights for the three units I'm keeping, and replacing the layer-3 rows so the unused units contribute nothing.

Writing the layer-2 weights for the hover unit now, with the absolute-value staircase terms set to a small coefficient.

Still writing the layer-2 and layer-3 weights: the hover unit's staircase terms are set, and now I'm filling in the leg-contact unit and the output rows.

Checking the descent profile now: the worst case is a starting vertical velocity of about -4.3 m/s at height 1.4, which already sits past the -0.52 observation threshold, so the main engine fires immediately.

Now I'm checking whether the hover term still triggers the main engine correctly once the lander is moving sideways, since the 0.05 threshold has to hold there too.

Still writing the first-layer weights for the lander policy, checking the cross-term signs on the angle and hover units.

Still filling in the first-layer weights: the position and velocity units, the absolute-value steps, and the leg-contact unit each get their row and bias.

Still filling in the policy weights, and the remaining rows are just zeros. I'm checking why the hover trace stalls: the main-engine logit wins most steps, so the lander holds altitude instead of descending.

Still writing the weight matrices, filling in the zero rows and the unit-specific entries for the first layer.

Still writing the weight matrices: filling in the zero rows and the bias vector, then the layer-2 entries for the three kept units.

