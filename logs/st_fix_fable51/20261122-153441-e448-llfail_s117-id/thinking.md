I'm weighing a different route: rather than retraining, I'd write a hand-built controller and set every weight of the 8→64→64→4 tanh network to implement it. For LunarLander's discrete actions, I'm recalling the standard gymnasium heuristic, which steers toward a target angle built from the lander's angle and angular velocity.

Still working through the heuristic's clipping and hover logic, and how to approximate those comparisons with tanh units in the network.

I'm settling on logits that are linear in the pieces I've already defined: the hover term for the main engine, the angle term for the side engines. The tricky part is that the rule compares the hover value against the absolute value of the angle term, which a single linear logit can't express, so I'll need tanh units to produce the absolute value and the gating.

I'm noting that the heuristic's decision can be written as argmax over four logits: a constant 0.05 for no-op, a for left, h for main engine, and -a for right. Since argmax ignores scale, I only need the network to produce a and h approximately linearly, with the clipping, the absolute value, and the leg-contact override handled by the tanh units.

I'm working out how to approximate the heuristic's absolute-value term for the hover target, since tanh alone doesn't give |x| directly and I need a workable substitute.

I'm checking whether |x| can be built from tanh units: a shifted pair of tanh terms gives an even bump that is flat at large |x|, not a growing line, so it won't work over the full range. I'd have to restrict the input to a small interval where a quadratic-like shape approximates the absolute value.

Whether the hover target is needed at all: I could set it to a constant, since the lander still descends under the heuristic without the horizontal adjustment. I'm checking that against the start state, where vx is around 0.58, which is large, so dropping the term may matter more than I'd like.

Checking the lander's target vertical speed against the engine's actual thrust, since the raw numbers suggest the hover rule asks for a descent faster than the engine can produce.

Working out the lander's per-step velocity change from the engine impulse and mass, and converting that into the observation's vertical-speed units.

I'm checking the engine's per-step effect: about 0.048 obs units of upward velocity from the main engine against roughly -0.027 from gravity. Then I'm recalling that the heuristic is known to land most of the time, but the pad is only at |x| ≤ 0.2 and terrain outside it can sit higher, so an off-pad landing is still possible.

I'm checking the leg-contact override: once the legs touch, the angle target drops to zero and the hover target becomes a pure vertical-speed damping term, so the side engines stay quiet. Without that override, a small horizontal offset would keep the side engines firing after landing.

I'm considering a leg-contact gate: a big positive bias on logit 0 whenever either leg touches, so the no-op wins over the side engines once landed. I'm still weighing whether that would also block the main engine during a bounce.

I'm deciding to leave the leg-contact gate for later. Once the legs touch, I'd rather suppress the side engines and treat the main engine as a damping term, since the heuristic only fires it occasionally after touchdown.

Settling the leg-contact case: once a leg touches, a large boost on the no-op logit means the lander takes no action, which should make the landing deterministic. The remaining worry is a tilted touchdown that slides off a slope outside the pad, though the heuristic has the same weakness. With no engines firing after contact, the body should fall asleep as its velocities drop below the thresholds.

I'm defining the lander's target angle as a clipped mix of horizontal offset and horizontal velocity, and approximating that clip with a scaled tanh so it stays smooth.

I'm making the target angle a smooth clipped function of the horizontal offset and velocity, and I'm working out how to build the hover target's absolute-value term from a pair of tanh units.

I'm considering whether the hover target really needs the absolute-value term, and whether a constant target would be good enough instead.

I'm checking whether the hover target really needs its |x| dependence: if it stays constant, the lander would descend straight down and touch down off the pad, so the hover target has to drop as the lander moves closer to center.

I'm testing whether two mirrored tanh units, offset by a constant, give an even bump that is zero at the center and levels off at a fixed height beyond a threshold. Choosing the gain and offset would set where that step happens and how sharp it is.

I'm checking the absolute-value substitute by evaluating a pair of shifted tanh units at a few points: the sum is near zero at x = 0.1 and starts to rise past x = 0.2, which gives a gradual ramp I could use for the hover target.

I'm evaluating the tanh-pair step at a few more points, and the sum climbs steadily from about 0.2 near x = 0.2 to roughly 1.3 by x = 0.7, so it works as a soft ramp for |x| over that range.

I'm checking the tanh-pair approximation of |x| at more points, and the scaled version tracks 0.55|x| reasonably well, running a little low near the center. That's acceptable since the pad sits within |x| ≤ 0.2. I still need to double-check the heuristic's hover rule against the original.

Working through the hover rule's thrust condition: with the target at zero, the main engine only fires once vy drops below about -1.5. I'm estimating how long free fall lasts from rest and how far the lander drops before that happens.

Working out how long free fall lasts: with vy still near zero, the hover rule won't fire until the lander's downward speed grows past roughly -1.5 obs units, so I'm estimating how many steps of gravity that takes and how far the lander drops in the meantime.

I'm checking how fast the main engine can brake the fall: from the heuristic's hover rule, the lander should settle near a terminal descent of about -0.1 in observation units, which the engine's deceleration should be able to produce.

I'm sketching the network's final layer, so I'm now checking the engine's braking against the hover target's tracking demand: it's roughly 0.025 per step versus 0.021 available, which should still be fine since thrust keeps firing and catches up.

Setting up the first layer's units now: one tanh unit takes the scaled horizontal offset and velocity to drive the target angle, and I'm working out the gains that keep that mapping roughly linear.

I'm now setting up the first-layer gain for the angle-related unit, choosing a factor so the combined term stays roughly linear in the angle and angular velocity.

I'm settling the layer-2 design: each unit should carry a scaled copy of the angle target, its negation, the hover term, or a constant, and I'm keeping the scale the same across units so the tanh compression stays roughly even.

Now I'm checking whether the layer-1 compression on the linear angle term is acceptable, and I'm settling on a gain of 0.5 so the hover term stays roughly linear through the tanh.

I'm turning to the hover unit's inputs: the two tanh terms give the |x| ramp, and I'm setting the bias of the layer-2 hover unit to absorb the constant part. Next I'm working out the vertical altitude and vertical speed term, scaled the same way, so the hover logic is complete.

I'm setting up a layer-1 unit for the legs: a tanh of their summed contact flags, which saturates to about 1 when either foot touches down. The plan is to feed that unit into a layer-2 unit with a large weight, so that ground contact pushes the action logit toward zero regardless of the other terms.

I'm setting the logits for the layer-3 output: the action-0 logit gets a constant from a small tanh value plus a large boost from the leg-contact unit, while the other logits come straight from the angle and hover units.

I'm working out whether the legs-on case should also depend on vertical speed: with the lander touching down and y near zero, the hover term reduces to roughly -0.5 times vy, so a leg-contact unit could reuse that signal.

I'm checking whether landing outside the pad changes the leg-contact logic: with both legs on the ground, the main engine should fire only when the hover estimate, built from vertical speed, altitude and the pad-offset term, rises above the 0.05 threshold.

I'm checking the hover term at the edge of the pad: with the legs on the ground and y near zero, the main engine would stay quiet at rest for |x| up to about 0.2, but around x = 0.3 the hover estimate would cross the 0.05 threshold and fire it. Since that position is already past the pad and counts as a failed landing anyway, I'm treating it as acceptable.

I'm checking whether a slightly larger leg-contact bonus on the main-engine logit keeps it from firing at rest near the pad edge, since the hover term would only win above about h = 0.1.

I'm settling the post-touchdown bonus so the main engine fires only when the hover estimate clears about 0.1, which means a fairly hard descent, and I'm checking what rate that corresponds to.

I'm checking the initial random impulse next: the first step pushes the lander sideways and down, so the observed horizontal and vertical speeds could reach roughly 0.8 and 0.5, and I'm looking at how that lines up with the trace.

Checking the initial velocities again: the first random push could leave the lander drifting at roughly 0.8 sideways, so the angle target has to lean against that. Now I'm looking at why the trained policy got stuck: it keeps firing the main engine around y≈1.2–1.8, mostly through the bias on that output and the positive weights in its last layer, so it balances at zero vertical speed and never descends or recenters horizontally.

Now I'm checking the policy's weights for the main-engine bias: the layer-1 units keyed to vertical speed dominate, so the network acts as a vertical-speed regulator that holds vy near zero. The largest output bias, on the main-engine logit, means it fires by default, and from about step 50 the lander sits at roughly vy ≈ 0 while y climbs from 1.17 to 1.80 and x drifts to 0.67.

I'm now writing out the weight matrices: the first layer, its biases, and the second layer, which means filling in a large block of mostly zero rows. I'm wondering whether I can leave the unused hidden units at zero instead of writing each row out.

I'm zeroing out the unused hidden units in the first layer, so their outputs stay at zero and the later layers only depend on the units I'm actually using. That means rewriting the first-layer weights and biases for the used units, and the second-layer rows that read from them.

I'm now filling in the first-layer weights for the designated units, like the angle-tracking unit that mixes x and vx, and the one keyed to angle and angular velocity. Everything else in that layer gets zeroed so the later layers stay clean.

I'm filling in the first-layer weights for the remaining designated units, like the one that compares x against a shifted threshold and the one keyed to vertical position and speed. The leg-contact unit gets large input weights so it saturates once either foot touches down.

I'm now assigning the first hidden layer's weights: one unit for the angle target, one for the angle and spin correction, and the rest zeroed out. Next I'm starting the second layer, where the first unit combines the angle-target unit and the correction unit with a steep gain.

Writing weight entries for the second layer...

Writing the output layer now: the third layer's weights route the main-engine logit through the leg-contact unit with a large gain, and I'm checking that the action ties resolve to action 0 at rest.

Checking the heuristic's action priorities against the argmax over (0.05, a, h, -a): main fires when h beats both |a| and the 0.05 threshold, and otherwise the side engines take over by the sign of a.

Checking the heuristic's action priorities against the argmax: the main engine fires only when the hover estimate beats both the side-engine magnitudes and the 0.05 threshold, otherwise the side engines follow the sign of the angle term, and the rest stays idle, so the two match. I'm also wondering whether the heuristic is robust enough, since it occasionally lands outside the pad or crashes on rough terrain, and whether a stronger x-centering gain would help.

I'm checking the heuristic's reported scores: it tends to average somewhere in the 150–250 range, so it should be a reasonable target, and I'm also noting the tanh-clipped angle target at vx≈0.8 gives about 0.39.

I'm checking the hover term at x≈0.6: it works out to about 0.36, close to the 0.33 I expected. Then I'm confirming the touchdown behavior, since the heuristic should keep descending until the speed drops to roughly 0.1–0.15 in observation units, which is about 1 m/s.

Zeroing the unused weight rows and setting the biases for the designated units now, starting with the first-layer entries for the angle and hover units.

I'm zeroing out the second-layer rows for the first six units and filling in only the entries that carry the heuristic's signal, since the other columns would otherwise feed stale values into the output logits. Then I'll check that the fallback logits stay small enough that the contact-driven action still wins.

Now I'm double-checking the sign convention for the angle term, since the heuristic uses 0.5 times the x-position plus the horizontal velocity as its target.

Now I'm laying out the first-layer weights row by row, starting with the x-position row, so the hidden units line up with the designated roles.

Writing the first-layer weight rows now, starting with the x-position row.

Now I'm writing out the weight diagnosis: the policy acts as a vertical-speed regulator with a default main-engine bias, holding vy near zero and hovering without ever descending, and it has no altitude or x-position target, so it never lands within the 1000 steps.

