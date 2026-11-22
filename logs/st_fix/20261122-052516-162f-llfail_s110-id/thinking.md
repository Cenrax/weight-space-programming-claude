I'm going to hand-build the policy inside the network, using a few hidden units as a heuristic controller and zeroing out W3 for the rest. The heuristic is a target angle from the state, clipped to a small range, plus a hover target.

Still writing the controller logic...

I'm weighing whether the hover target can drop its dependence on x, since approximating |x| with hidden units is awkward. Setting it to zero would make the controller descend at a rate tied to the current height and vertical speed.

I'm checking how the hover target's units play out: the vertical velocity in observation units converts to a decay rate of about 1.125 per second, so the descent is governed by the height and speed together.

Now I'm checking whether |x| can be approximated with a bias-shifted tanh pair in the second layer, since a pure linear term won't capture the absolute value.

Still working out how to approximate the absolute value with tanh units, so I'm checking whether a shifted pair can produce a bump-shaped term that stands in for |x|.

Checking whether a shifted pair of tanh units gives a usable bump: at x=0.2 the difference is about 0.61, and at x=0.4 it rises again to about 0.68, which doesn't match the shape I wanted.

Checking the bump numbers at a few points: the difference of the shifted tanh pair falls from about 1.43 at x=0 to about 0.09 at x=0.8, so subtracting it from a constant gives something that grows with |x|, though the values don't yet line up well with 0.55|x|.

Now I'm working out the decision logic, which needs the action choice expressed as linear logits over the angle and hover targets.

Now I'm checking whether linear logits can reproduce the heuristic's decision rule exactly, setting the threshold, the angle term, and the hover term as the three action scores.

Now I'm seeing that comparing the hover and angle terms works even with tanh squashing, since an odd monotonic function preserves the ordering of |A| against Hv. So I can pass both through the same tanh scale in layer 2, map the threshold to a constant bias, and set the logits to hA, -hA, and hH.

I'm working out how to get the absolute value in layer 1, since a single tanh unit can't produce |x| directly. The plan is to compute the angle term and the hover term as separate units, then let layer 2 handle the comparison so the decision logic still reduces to the same threshold rule.

Next I'm squashing the clipped angle target through a single tanh, which gives a smooth bounded stand-in for the clip. That lets me write the angle error as 0.2c - 0.5·angle - angvel, where c is the tanh unit.

I'm working on the leg-contact case now: when a leg touches down, the angle term should drop out and the hover term should become just the vertical velocity. Rather than gating that with multiplicative logic, I'm considering whether a strong bias toward the do-nothing action is enough, since the lander is usually slow at touchdown anyway.

I'm considering a contact unit in layer 2 that switches on when either leg touches, so its weight can push the do-nothing logit up during landing.

Now I'm checking whether a leg-contact unit can switch the do-nothing logit on, and I'm leaning toward skipping a separate main-engine term since the lander should already be slow at touchdown.

Now I'm setting the units concretely: some first-layer columns get overwritten for the angle and hover features, a few second-layer units are used, and W3 is reset so that only those rows carry weight.

Still going through the weight edits, but now I'm working out how to set the layer-2 rows so the unused units don't feed into the output.

Still writing out the weight edits, now for the first-layer clip unit that turns the angle target into a smooth bounded value.

Now I'm sizing the angle and hover units in the first layer, with the angle term at a small scale so the tanh stays close to linear.

Now I'm checking the absolute-value bump with a pair of shifted tanh units. Subtracting them gives a term that tracks about 0.15 times the distance from the center, and at x=0.2 and x=0.4 it comes out close to the 0.55|x| target, though the fit isn't exact.

Still working through the layer-2 units, now setting the absolute-value-style comparison for the action logits.

Still working out the second layer: I'm checking how the contact unit's pre-activation should be scaled so it saturates cleanly when a leg touches.

Setting up the contact unit's output weights now: the logit for the do-nothing action gets a contribution that is large when a leg touches and small when not, with the bias chosen so it reduces to the plain threshold value without contact.

Still working out the logit offset for the do-nothing action; the contact term leaves a small residual, so I'm checking the exact threshold it shifts.

Checking the heuristic's action mapping: when the angle target is above +0.05 it chooses action 1, so the logit layout needs to match that ordering.

Checking the heuristic's action mapping against gymnasium's source, where the angle target above 0.05 selects action 1.

Checking the rest of the heuristic's branch logic: a leg contact zeroes the angle term and reduces the hover term to just damping the fall speed, and the discrete action picks the hover engine when that target clears both the angle magnitude and 0.05, otherwise the side engines by sign.

Now I'm checking the heuristic's sign convention: a positive angle tilts the tip so the main engine thrust pushes toward -x, which means a positive x target produces a leftward correction, so the controller logic is consistent.

Still working out the second-layer weights, now setting the first unit so it combines the angle and angular-velocity terms.

Now I'm fixing the second-layer weights for the hover unit, combining the first-layer terms with a scale of 5 and a bias of about 1.07.

Still writing out the weight edits, now setting the first-layer columns for the angle-clip and hover units.

Still writing out the weight edits, now for the output layer rows that carry the action logits.

Checking the bias on the do-nothing logit: the contact term contributes about -4.995 when no leg touches, so setting the bias to 5.240 brings the effective threshold back to 0.2449. Ties resolve to the lowest index, and when the hover term is zero, the do-nothing logit still wins.

Still working out the second-layer weights, and I'm stuck on how to zero out columns 0 through 2 for the unused units without writing out dozens of individual edits.

Still writing out the first-layer rows, now zeroing every unit past the first six so they stay silent.

Still filling in the first-layer rows: the x row gets weights on the angle-clip and hover units, the y and vy rows feed the small hover correction, and the angle rows drive the clip unit. Then I'm setting the bias vector so the unused units stay at zero.

Now I'm checking the initial state against the heuristic: with the lander near the center and moving sideways, the hover term comes out negative while the angle term is positive, so the main engine stays off and the left orientation engine should fire.

Now I'm checking the timing: the heuristic falls freely at first, then the hover term takes over once vertical speed matches the target, so the descent should be fine.

Still writing out the weight edits, now for the second-layer column that sets the hover term's response.

Still filling in the first-layer rows, now setting the x and vx weights on the angle-clip and hover units.

Still filling in the first-layer rows, now writing out the zeros that keep the unused units silent.

