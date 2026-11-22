I'm going to set the weights so the network reproduces a known heuristic controller, using the hidden units to approximate it. The heuristic computes an angle target from the first and third state values, clips it, and derives a hover target from the absolute value of the first state.

Next I'm laying out the heuristic's branch conditions as a set of linear logits, so the hidden layers can carry the angle and hover terms through to the output.

I'm checking whether applying the same monotone squashing to both the hover and angle terms keeps the comparison H > |A| intact, which it does since tanh is odd and increasing, so the threshold just shifts to its tanh image.

I'm checking whether the main engine's weaker thrust still beats gravity, so I'm estimating the impulse per step from the throttle and the nozzle factor.

I'm working out the lander's mass from its polygon area: about 867 square pixels for the body and roughly 64 for each leg, which comes to around 4.96 kg. That gives a gravity force of about 49.6 N, and I'm about to compare it against the per-step impulse from the main engine.

I'm checking the engine numbers again: the weakened main engine gives about 1.39 N·s per step against roughly 0.99 from gravity, so it still climbs but with less margin, and the heuristic will need to start braking earlier. I'm now looking at how the hover target depends on vertical speed to work out when the firing condition kicks in.

I'm now checking the vertical speed target: the condition works out to a descent speed proportional to height, about 1.125 times the height in physical units. To track that, the deceleration needed is roughly 1.125 squared times the height, and I'm weighing that against the roughly 4 m/s² the weakened engine can supply.

I'm checking the lander's fall from about 9.3 m against the speed I want it to track, and the two curves meet near 6.6 m at roughly 7.4 m/s. From there I'd need about 1.27 times the height in deceleration to keep following that target, which is more than the weakened engine can supply.

I'm checking whether the tighter descent condition still leaves enough margin: the stopping distance at full thrust comes out about 6.8 m against the 6.57 m I have left. The +0.1 offset in the firing condition means the engine kicks in a bit later than the pure tracking target would suggest.

I'm considering whether to make the hover gain smaller, since the weaker engine leaves less margin for a firm descent target and the initial random push can add downward speed.

I'm weighing a linear target for the descent speed against the deceleration it would need, which grows with height and may be more than the weakened engine can supply. A bang-bang approach, thrusting continuously when the lander falls behind the line, still works as long as it stops before reaching the ground, so the hard part is the handoff point where free fall meets the target.

I'm working out the stopping distance for a gentler descent: with the target speed set to half the height, the meeting point with free fall lands near 8.4 m at about 4.2 m/s, leaving a comfortable margin under the engine's deceleration limit. The trade-off is that the lander descends more slowly, so I'm checking whether that margin holds once the random initial push is added.

I'm testing a slower descent target of about 0.75 times the height, and the numbers still work: the stopping distance stays under the remaining height, with room to spare.

I'm converting the target descent speed into observation units, which gives about 0.53 times the height, and setting the hover term to scale the vertical-speed contribution accordingly.

I'm turning the descent target into a gentler one, with the hover term at 0.5 times the height error minus 0.95 times the vertical speed. That puts the firing threshold at about 0.4 m/s on landing. I'm also checking whether the hover rule still holds once the legs touch the ground, since it could leave the lander stuck if the angle term is large.

I'm noting that the legs-contact override has to stop the main engine from firing on the ground when the horizontal offset is large, since that would lift the lander off. I also want to keep the side engines quiet there, because constant firing would stop the body from going to sleep. So while the legs touch, the output should favor doing nothing, with the main engine only firing if the vertical speed is strongly negative. My plan is to add a large term to the main-engine logit driven by the two leg contacts, built through a hidden unit in the first layer.

I'm adding a leg-contact term to the main-engine logit, built from two hidden units that flip sign with contact, so the output is roughly zero when the legs are free and large when they touch. Then the weight is scaled so that the contact term outweighs anything the heuristic could add, which keeps the lander from lifting off the ground.

I'm deciding whether the leg-contact override needs to block the main engine when the lander is still descending fast, and I'm leaning toward doing nothing once a leg touches, since the descent target already keeps landing speed small. I also need to keep the angle correction from firing on the ground. The absolute-value term for the hover target is the part I'm still weighing, and I'm considering whether to drop it or approximate it with tanh units.

I'm considering how much the absolute-value hover term matters now that the descent is slower, since there's more time to correct horizontal drift before touchdown. The initial sideways velocity is still sizable, though, and the angle controller is what has to counter it, so I'm keeping the sign convention the heuristic already uses.

I'm weighing whether to keep the absolute-value term for horizontal drift, since a linear unit can't represent |x| directly. I'm considering approximating it with tanh-based units, though that risks breaking the exact linear comparison the hover rule depends on.

I'm checking whether a pair of tanh units, one on +ax and one on -ax, can stand in for |x|: their sum is even in x and falls off as |x| grows, so its negative rises with |x| and might roughly mimic the absolute value over a moderate range.

I'm thinking about how to approximate the absolute-value hover term with a pair of tanh units, so the even-symmetric shape can stand in for |x| in layer two.

I'm keeping everything in the linear regime with small scale factors so the tanh saturation stays negligible, then scaling the logits afterward. The side engines don't change, so the angle controller still works as it did before the engine was weakened.

I'm considering clipping the angle target with a tanh unit instead of a hard clip, so it saturates near ±0.4 when the horizontal velocity is large. That would keep the tilt from cutting into vertical thrust, and I'm working out how that unit feeds into the angle error term.

I'm weighing a tilt cap of 0.3 instead of 0.4, since the weaker engine leaves less vertical margin, though that would slow the horizontal correction.

I'm weighing whether a tilt cap of 0.3 or 0.4 gives enough vertical thrust margin near the ground, and I'm leaning toward 0.3 since the weaker engine leaves less slack.

I'm checking the lateral drift: with the lander hovering at a tilt of about 0.3, horizontal acceleration is roughly 3 m/s², so the initial sideways speed could be killed within a couple of seconds. The free-fall phase at the start leaves some drift before the main engine engages, but the x target term should bring it back toward the pad.

I'm weighing whether the |x| hover term is worth the extra units, since without it the lander settles toward the ground over about two seconds, and the horizontal correction from the angle target has its own time constant to work within.

I'm weighing whether the |x| hover term is worth keeping, since the horizontal correction from the angle target has a slow mode of about 3.4 seconds, which is slower than the descent. Increasing the x gain in the angle target is another option, though that departs from the tested heuristic, so I'm leaning toward keeping the |x| term instead.

I'm trying to approximate |x| with a pair of tanh units, tanh(a·x − b) and tanh(−a·x − b), whose sum sits near −2tanh(b) at the center and flattens out to zero far from it. Setting a = 4 puts the transition around |x| = b/4, so I can shift the constant to get the rising shape I want.

I'm checking the values of the |x| approximation at a few points: the tanh pair gives about 0.10 at |x|=0.1, 0.38 at 0.2, and 0.74 at 0.3, so it rises in roughly the right shape.

I'm checking the tanh-pair approximation of |x| at a few more points, and the values rise roughly like 0.55|x| until saturating near 0.3 at larger offsets. I'll scale it by 0.2 and fold it into the hover target term.

I'm working out the hidden layer's logits now: the tanh-pair hover term contributes about 0.1 times the sum of those two units plus a constant 0.152, and the second layer will stay in its linear regime with tanh scaling. The leg logit stays separate from the angle and hover logits.

Now I'm deciding how the hidden layers handle each branch, and I'm leaning toward linear-ish units scaled so the tanh comparisons stay exact.

I'm going through how to wire the weight matrices so the second hidden layer can take the remaining linear and tanh terms, and I'm planning to zero out the extra connections so the new units don't interfere with the existing ones.

I'm zeroing out the other first-layer units so only the ones I've set are active, then rewriting the matching rows of the second-layer weights for those units.

Now I'm working out how to zero out the other units, so the edits only touch the rows and biases for the units I'm using.

I'm settling on a clip level of 0.3 for the angle target and using tanh for a softer limit, though I'm checking whether 0.35 gives better gain near the edge.

I'm settling the first-layer units now: one tanh unit for the clipped angle target with a 0.35 limit, then a combined tanh unit on angle and angular velocity at a small scale so it stays close to linear.

Now I'm checking the sign convention for the angle target against the heuristic's branch thresholds, since the comparison direction decides which engine fires.

Still writing the heuristic's code, now the angle target clipping and hover target lines...

Checking the sign of the heuristic's branch: the hover condition fires first, then the angle thresholds decide between the side engines.

I'm checking the torque direction for the left engine, which pushes the lander counterclockwise and so increases the angle, matching the positive angle-todo case. Next I'm settling the descent term for the hover target, with the vertical velocity gain still to be chosen.

I'm checking the descent gain against the starting conditions: with the lander falling at about 0.53 m/s and the hover term still negative, it won't fire the main engine at first, so it falls freely until the vertical speed matches the target rate of descent.

I'm checking the free-fall phase numerically: the descent line has a decay rate of about 0.592 per second, so the lander should start following it near 8.8 m and stay within the 4 m/s² thrust limit.

I'm checking whether the leg-contact height lines up with the landing threshold, since the heuristic's touchdown point depends on where the legs sit relative to the lander's center.

Checking the landing assumptions: the pad sits on flat ground, so a touchdown height of roughly zero on the y observation should hold, and a slightly positive offset still leaves the descent rate near half a metre per second. If the lander drifts off the pad, the terrain could be higher than the pad level, which only matters in that case. Once the legs touch, the plan is to do nothing, though a bounce or a tilted leg contact could still tip it over.

Next I'm writing the hover part of the heuristic as a combination of the two tanh units plus the linear y and vy terms.

Now I'm writing the leg-contact unit as a tanh of the two leg signals minus a fixed offset, and I'll be defining the second hidden layer units next.

Still setting the second hidden layer's weights for the remaining units...

Still writing the logit weights for the branch decisions...

Checking the leg-contact offset: the no-legs value comes out to about -0.962 and cancels the offset with very little error, but I'll make the leg term more saturated instead so the threshold doesn't depend on that tiny precision.

Still setting the leg term's offset so the no-legs case cancels and the leg branch fires cleanly...

Checking the logit comparisons: the hover branch should only beat the others when H is above 0.05 and above |A|, and the ties resolve to the lowest index, which matches the heuristic. The logit weights for the angle and leg terms look consistent with that.

Next I'm checking the angle limit: the target is clipped by a soft tanh, and with the starting horizontal velocity the angle target sits around 0.33 rad, which is still within range. I'm also wondering whether the horizontal correction will be too slow compared with the descent, since the heuristic works with faster descent.

Now I'm checking the hover term's sign and scale: the hover target contributes a constant offset that vanishes at x=0, and I'm setting the vertical-velocity gain by matching the linear unit's coefficient.

Checking whether the hover branch can stall: if the lander's horizontal offset stays around 0.15, the hover target stays positive, so I'm estimating what the target value works out to at that offset.

Checking the hover target at a small horizontal offset: around x=0.15 it comes out near 0.044, so the lander still sits about 0.3 m above the pad and won't fire at rest. At x=0.3 the hover point rises, so the lander holds a little above the pad while it corrects sideways, and it should descend as x shrinks. Whether that convergence is fast enough is the open question.

Checking the hover target at x=0.25 shows it falls to about 0.012, which means the lander would effectively land while still well off the pad, since the pad limit is |x|≤0.2. The heuristic would behave about the same way, so the horizontal correction has to happen during the descent itself. I'm thinking about scaling the hover target's x-dependent term up from 0.2 to 0.3 to pull the lander toward the pad harder.

Now I'm trying a steeper transition for the x-term in the hover target, scaling it to 0.3 so the lander hovers above the pad rather than landing early while still off-center.

Checking the hover target's x-dependence with a sharper transition: at x=0.15 it comes out near 0.034, so the lander would still stay above the pad, while at x=0.25 it rises to about 0.16.

Trying a sharper transition for the hover target's x-term, centered at 0.15, so the lander stays above the pad until it's centered. Recomputing the sample values at x=0, 0.1, 0.15 and 0.2 to check where it starts landing.

Now I'm testing the hover target with a sharper x-transition: at x=0.15 it lands, at x=0.2 it barely clears the pad, and at 0.3 it sits roughly half a metre up.

Checking the hover target's offset: with the x-term scaled to 0.25 and the transition centred at 0.15, the lander should stay off the pad at x=0.15 but descend to roughly 0.3 m at x=0.2, so I'm writing out the hover coefficients from that.

Still writing the hover target's weights in the second layer, with the sum of the two tanh units scaled down and the bias set to cancel at x=0.

Checking the free-fall phase: the lander's descent and the pad-contact timing still need to line up with the legs.

Still filling in the first-layer weights row by row, with the position and velocity rows feeding the tanh units.

Still filling in the second-layer weights, with the leg units and the hover sum feeding the output.

Still filling in the second layer's bias and the output weights, checking the hover and angle units against the heuristic.

Still working through the final weights, checking the bias terms so the logits line up with the heuristic's branches.

Checking the trajectory against the original run: the lander mostly fires the main engine and drifts right, so I'm comparing the angle at the first step, where the side engine should tilt it back leftward.

Now I'm writing out the weight matrices row by row, starting with the first row for the x-coordinate input.

Still filling in the first-layer weights for the remaining rows, the velocity and leg inputs feeding their tanh units.

Still filling in the first-layer weight matrix row by row, writing out the remaining entries.

Still writing out the first-layer weight rows, filling in the remaining zeros and the bias vector.

Still filling in the second-layer weight rows, with the zeros padding out the rest of each row.

