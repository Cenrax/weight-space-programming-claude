The policy is still hovering and creeping upward instead of landing, even though it fires the main engine about 58% of the time. With MAIN_ENGINE_POWER at 10.4, it seems to be over-firing the main engine, so I'm considering a hand-built controller in the network weights instead of continuing to tune the learned policy.

I'm writing out a heuristic controller from gymnasium, with angle and hover targets computed from the state, and working out how it maps onto the discrete actions. Next I'm checking whether a weaker main engine still gives enough thrust to make that heuristic work.

I'm working out the lander's mass and thrust-to-weight ratio: with the main engine at 10.4 the per-step thrust gain is about 0.28 m/s against gravity's 0.2, so the engine can still hover at roughly 71% duty cycle. I'm checking whether that margin is enough for the heuristic controller to work at the weaker setting.

I'm checking the heuristic's descent target against the lander's height: near the ground the target vertical speed shrinks toward zero, and I'm converting the observation units to work out whether the weaker engine can still meet it.

I'm checking whether the weaker engine can still decelerate at the rate the heuristic needs, which works out to about 4 m/s² of net upward acceleration per step. Converting that into observation units, I'm comparing it against a target where the descent velocity is set to the current height, so the required deceleration works out to roughly 1.125 times the speed.

I'm checking whether the decel the weaker engine can provide keeps up with the heuristic's velocity profile, since the required deceleration grows with speed and the engine's capacity is fixed. Early on the starting velocity is small enough that it should hold, but I'm working out where tracking would start to fail.

I'm checking the free-fall case here: if the lander's descent is slower than the target, the engine cuts off and gravity pulls it down at about 1.33 observation units per second squared. Once its velocity catches up to the target, the engine turns back on, but the target keeps falling faster than the engine can decelerate, so the lander will keep descending more quickly than the target. I'm starting the simulation from height 1.4 with zero initial velocity to see how that plays out.

I'm checking the free-fall estimate: meeting the target happens around t≈0.74 with the lander at about 0.99 height and vy near -0.99. From there, full thrust can't decelerate fast enough to stop before touchdown, so I'm working out what the residual impact speed would be.

Checking whether a slightly more conservative target, like a descent speed set by half the height, would avoid the risky landing at about 1.5 m/s. I'm leaning toward designing a custom controller rather than copying the heuristic's exact thresholds, since the weaker engine changes the margins.

I'm working toward a velocity target of the form vy = -k·y, and I'm checking what deceleration that would demand at each height, since the weaker engine caps how fast the lander can slow down.

I'm checking the damping term next: with a gain of 0.5 on the descent target, the required deceleration stays under the engine's limit near the top, and I'm estimating how long the descent takes to reach the ground.

I'm settling on a minimum descent speed added to the target, so the lander still touches down gently at around 0.4 m/s instead of creeping to a stop. Once a leg touches the ground I plan to cut the main engine, which should be fine at that low speed. I also still need to keep the horizontal position within about 0.2, since the initial sideways push could be fairly large.

I'm converting the initial sideways velocity into observation units, where the x-velocity scales by 0.2 per m/s, and the position rate works out to about half the observed x-velocity.

I'm working out which way the angle has to tilt to cancel the sideways drift: the controller targets an angle from position and velocity, and I'm checking the sign convention to see whether a positive tilt pushes the lander left.

I'm settling on the decision order for the controller: main engine first when the hover correction outweighs the angle correction, then side thrusters for angle, otherwise nothing. I still need to turn those priorities into logits the policy can output.

I'm mapping the heuristic's decisions onto logits: the hover correction becomes one output, the angle correction another, and a constant baseline for doing nothing. Next I'll build the hidden tanh layer so it approximates those linear quantities, with the angle clipping and the leg-contact case handled there.

Now I'm turning the angle target into a soft clip, using a tanh unit in the first layer so the clipping happens through saturation rather than a hard cutoff.

I'm setting the angle term up as a hidden unit that soft-clips the target tilt, with a second unit for the angle and angular-velocity damping, so the controller's angle correction stays roughly linear for small values.

I'm checking whether the tanh in the second layer preserves the comparisons I need: since tanh is monotone, comparing tanh(kH) against tanh(k|A|) gives the same ordering as comparing H against |A|, so the argmax logic still matches the heuristic.

I'm setting the two gate units to the hover and angle corrections, so the logits reproduce the heuristic's decision order through a monotone tanh, and I'm keeping the first-layer tanh near its linear region so the weights can be chosen with small error.

I'm defining the hover target H so the main engine fires when the lander drops too fast relative to a target height tied to horizontal offset, and I'm reworking the offset term so it stays a clean linear quantity.

I'm setting the hover term so the main engine fires when the descent rate exceeds a target that shrinks toward the ground and grows with horizontal offset, with an offset constant chosen to leave roughly 0.4 to 0.6 m/s at touchdown. I still need to check how the angle-correction override interacts with the main engine during the final descent.

I'm working out how the lander's height observation relates to the legs touching the ground, and I'm estimating it sits near zero at rest. At larger horizontal offsets the hover target would demand upward motion near the ground, so I'm checking where the equilibrium height lands.

I'm checking the descent gain again: k=0.5 seems fine against the deceleration limit, and the tilt only costs a factor near 0.92 on the vertical thrust, so the main engine still covers it. I'm also checking the starting state, where the initial downward speed is within the range the target can handle near y≈1.4. I still need to work out how long the descent will take at that rate.

Working out the descent timing: at the gain of 0.5 the height decays roughly exponentially, so getting from about 1.4 down to touchdown takes on the order of 226 steps. I'm still checking whether the horizontal corrections stretch that out, and how reliably the heuristic's angle target, 0.5x plus vx, brings the lander toward the pad.

I'm checking the horizontal drift: with the x-velocity term at 1.0 and position at 0.5, the sideways approach decays slowly, around 4 seconds, so I'm wondering whether the initial sideways velocity could leave the lander drifting for a while. Then I'm turning to the sign convention, checking whether firing the side engine with action 1 actually tilts the lander counterclockwise.

I'm checking the sign convention once more: firing the side engine with action 1 gives a counterclockwise torque, so the angle increases, which matches the heuristic's choice of action 1 when the angle correction is positive. I'm treating the heuristic's angle logic as trustworthy since it already works.

I'm making the legs-in-contact case a hard override: a large negative leg term gets added to each gate so the do-nothing logit wins whenever the lander is touching down.

I'm making sure cutting the engines on leg contact is actually safe, since after one leg touches the lander can still pick up a bit of vertical speed before the other leg lands.

I'm checking whether the hover term can stand in for the contact case: on touchdown with y near zero and x inside the pad, it reduces to roughly the heuristic's -0.5·vy rule, just slightly more eager to fire. The open question is whether that eagerness causes repeated main-engine bursts once the lander is at rest with vy near zero.

I'm checking whether the main engine would still fire too eagerly once the lander is on the ground, since even a small offset or slow vertical speed could push the hover term over the threshold. A quick fix is to subtract a fixed amount for each leg in contact, so the engine only fires when the descent is clearly too fast.

I'm checking whether y at rest comes out slightly negative, and I'm suppressing the side engines on ground contact so they don't keep the lander awake.

I'm going to keep the leg-contact suppression in the gate weights, reducing the hover term by a fixed amount per leg so the main engine only fires when the descent is clearly too fast.

I'm settling on the leg-contact handling: each leg in contact lowers the hover term by a fixed amount, so the main engine stays quiet on touchdown unless the descent is clearly too fast. Side engines get suppressed whenever a leg is down, which matches the heuristic and keeps the lander from being nudged once it's resting.

I'm double-checking whether the heuristic's angle-and-hover overrides still hold up once the main engine is weaker, since a large angle correction could block the main engine during the early descent and let the lander fall faster than intended.

I'm considering whether to scale the hover term by about 1.5 so it can outweigh the angle correction during the early descent, and I'm working out how to set the thresholds so the comparison still holds.

I'm folding the 0.75 scale into the hover term so the main engine's priority over the angle correction is stronger, which works out to roughly -0.75 times the vertical speed plus small height and horizontal corrections. I'm still checking whether that bang-bang vertical control settles once the target drifts slowly.

Now I'm settling the leg-contact term: each leg on the ground pulls the hover score down by 0.06, so the main engine stays quiet at rest. Checking the numbers, a lander at rest stays below the firing threshold, and one or two legs down still leaves it firing only when the descent is clearly too fast. That seems safe enough, so I'll treat this as fine.

I'm checking the angle target formula against the heuristic: the angle setpoint is a tanh of position and horizontal velocity, and the steering term subtracts half the current angle and the angular velocity. That matches the heuristic's structure, so I'm treating the sign as consistent with the environment's x-axis.

Now I'm checking how the absolute value of the x-position can be approximated, since the heuristic's hover target depends on it and the network has no direct way to compute it.

I'm looking for a smooth even function to stand in for |x|, since the network can't take an absolute value directly, and I'm considering a pair of shifted tanh units whose sum is roughly symmetric around zero.

I'm trying a smooth even approximation of |x| for the network, using two shifted tanh units whose difference gives a soft step that flattens out once x is well away from zero.

I'm trying a step-like even term that flips on once |x| passes about 0.2, and checking its values at a few points to see where the transition lands. I'm wondering whether to move the threshold closer to 0.15 so the hover target rises and stays above ground until the horizontal error is corrected.

I'm testing a smooth step function, scaled by 0.04 and centered near |x| = 0.22, to stand in for the horizontal penalty in the hover target. At x = 0 the term is close to zero, and by x = 0.2 it is about 0.03, which still leaves the target near or below ground, so the lander would land.

I'm checking the hold-height numbers at a few horizontal offsets, x = 0.25, 0.3 and 0.4, to see how high the hover target sits when the lander is far from the pad center, and whether a coefficient near 0.055 gives a clear lift.

I'm still weighing whether the absolute-value term for horizontal offset is worth keeping, since a crude even-function stand-in might be enough to hold the hover target up until the lander is centered.

I'm estimating how far the lander drifts horizontally during the tilt-and-brake maneuver, using the heuristic's saturated 0.4 rad target and the main engine's duty cycle to get a rough deceleration.

I'm working out a smooth stand-in for |x| using a shifted tanh step, with a narrow width so the hover target only lifts once the lander is clearly off-center. Its offset at x = 0 is small, so I'm adjusting the base constant to account for it.

I'm checking the descent target at a few horizontal offsets: at x = 0 the hover term barely bites and the lander keeps a slow descent, and at x = 0.1 it still descends gently, so the step function behaves as intended.

I'm checking the x=0.18 case, where the smooth step puts the hover target right at ground level, and I'm noting that x converging to zero should shrink the term so the lander can land. I'm also running the x=0.25 and x=0.4 values to see how high the target climbs at larger offsets.

Now I'm settling the hover height for the horizontal term, about 0.08 in observation units, which works out to roughly half a meter above the pad. Bang-bang hover near the ground might clip the legs, but I'll accept that for now. The horizontal loop should still converge to zero, since the angle target vanishes when vx is about -0.5x, so the term is safe to keep.

Still working through the weight layout: rather than rewriting every row of the 64×64 matrix, I'll zero out the unused layer-2 inputs and keep only the few units the controller needs.

Still planning the weight edits: I'll zero the first-layer rows and biases so the unused units output zero, which means their second-layer weights don't matter, and then set only the entries for the units I need.

Still laying out the layer-1 units for the controller: the first one is a clipped tanh of the position and velocity terms, and I'm now writing the linear angle-and-angular-velocity unit.

Still writing the layer-1 units: the pair that gives the soft step for |x| is next, with the shifted tanh terms set so their sum stays near 2 when the lander is centered.

Still setting up the layer-1 units: the two leg-contact units are next, one with a gentle slope on the summed leg signal and one with a steep slope. I'm also starting to rewrite the hover-height expression in terms of the step term.

Now I'm working out the leg-contact term, at about -0.06 per leg through the weight on the gentle unit, and then writing the layer-2 gain on the hover expression.

Still settling the leg-suppression term: with u6 near 0.96 the side-engine gate needs a large negative push, so I'm working out a gain k around 4 and a matching weight M to keep the side engines off while a leg touches.

Settling on k=2 for the gains, since it keeps the saturated values far enough apart to compare cleanly, and the leg-suppression weight of 10 still pushes the side-engine gate well below the cutoff.

Setting the shared bias for the side-engine gates: with k=2 the saturated values stay well apart, and a leg-suppression weight of 10 keeps the side-engine logits below the 0.0997 cutoff whenever a leg touches. Next I'm choosing layer-2 units 0, 1 and 2 for the hover and side-engine gates, and I'll need their W2 columns over the first seven layer-1 inputs.

Still writing the weight entries for the hover gate: the column for layer-2 unit 0 gets its contributions from the height and leg-contact units, plus a bias, and I'm starting on the column for the first side-engine gate.

Still filling in the W2 entries for the side-engine gates and the leg-suppression terms, then setting W3 so only the three chosen layer-2 units feed the logits.

Checking the t=0 state now: the lander sits at x=0 and y=1.4, with vx about 0.58, vy about -0.53, a near-zero angle, and a small negative angular velocity.

Checking the first steps of the controller against the t=0 state: the velocity feature gives a positive tilt term of about 0.31, while the descent check comes out slightly negative, so the main engine stays off and the lander rotates to build its tilt.

Checking the timing margin now: the descent needs about 0.28y of deceleration against roughly 0.53 of main-engine capacity at the start, and any time spent on the side engines eats into that, so I'll keep an eye on it.

The next stretch keeps checking the controller's timing: the main engine should self-balance, since the hover term grows as the vertical error builds and eventually outweighs the side-engine signal. On touchdown the speed should be around 0.45 m/s, and the remaining question is whether the landing stays within the pad's horizontal bounds.

I'm now worrying about terrain outside the pad, which can sit a bit above pad level, so if the lander drifts far sideways at low altitude it could clip a rise. The original heuristic hovers lower for large offsets, and I'm checking whether that still keeps it clear.

I'm checking the terrain near the pad, where the helipad sits at about a third of the max height. The chunk at x around -0.4 could be up to roughly 0.165 observation units above pad level, depending on the random height next to it.

I'm checking the terrain near the pad again, worried that the hover height of about 0.08 could leave the legs too close to higher ground at |x| around 0.4. I'm considering raising the hover target for larger horizontal offsets so the lander stays clear of the rises beside the pad.

I'm adding a second step term at a=0.35 so the hover height rises for larger horizontal offsets, which should keep the legs clear of higher terrain beside the pad. I'm weighing a coefficient of about 0.08, which would push the hover target up by roughly 0.32 observation units at the far side.

Now I'm working through the hover height term at larger horizontal offsets: the second step at 0.35 gives about 0.23 more target height at x=0.4, so the lander should clear the higher ground beside the pad.

Adding two more step terms on either side, so the hover target climbs for larger horizontal offsets. At x=0 they cancel out and add almost nothing, but at |x| around 0.4 the extra target height is roughly 0.23, which keeps the legs clear of higher ground beside the pad.

Now I'm adding a bias of 0.12 to the hover term, which brings the total to 0.2, and setting the two new step weights to 0.06. I'm checking that at x=0 the hover term comes out near zero, which it does (about 0.0056).

Checking the side-engine timing and the angular correction loop: each side-engine burst adds a small angular impulse, and since the controller cancels rotation through the angular-velocity term, it should settle without overshooting.

Writing the first-layer weight matrix now, with each row tied to one input feature.

Now I'm filling in the second-layer weights for the side-engine gates, with the three chosen units getting their column values and the leg-contact suppression term at -10.

Next I'm setting the final output bias to 0.0997, so the main engine only fires when its gate beats the cutoff. I'm checking the rest state on the ground: with the legs touching and x near zero, the hover term goes negative and the main engine is suppressed, so the lander just sits.

Checking the climb rate against the main-engine duty: at 58% firing, the impulse per step looks too small to explain the slow upward drift, so my mass or impulse estimate may be off somewhere.

Now I'm checking the mass estimate from the lander's polygon area, which comes out around 0.9 in scaled units, and I'm wondering whether that is why the main-engine impulse looks too weak to explain the slow climb.

I'm checking the mass estimate against the main-engine impulse: the lander's area works out to roughly 4.96 effective mass, so a full burn gives about 0.35 per step against gravity's 0.2. That ratio suggests the hover should sit near 57% duty, which matches the policy's firing rate, so I'm trying to work out whether the trace came from the standard environment or a modified one.

Working through the numbers, a net -0.033 m/s per step would mean the lander falls, so the 58% firing rate can't be the whole story for a steady climb. Either the trace came from the standard environment, or my mass estimate is off. I'm checking whether the side engines add any meaningful upward impulse, and they look negligible at small angles. I'm also converting the observed climb rate, about 0.03 per step, into real units to see whether it lines up with the impulse balance.

I'm checking whether the trace could be from the standard environment, since a 58% main-engine duty would only hold a steady climb with standard power. The other possibility is that my estimate of the dispersion-driven vertical impulse is off, though at zero angle it averages out to about 4/30 per firing.

I'm checking whether the hover-and-drift behavior comes from the network's weights, and whether a stronger or weaker engine would change what the policy does near hover.

Next I'm writing out the first-layer weight rows, and I'm about to lay out the final weights for the controller's last step.

Still writing the first-layer weight rows...

Still writing first-layer weight rows...

Still writing first-layer weight rows...

Still writing weight rows...

