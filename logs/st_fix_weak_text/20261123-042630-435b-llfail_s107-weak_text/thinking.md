I'm going to skip the weight-tuning approach and write a hand-designed controller instead, using the gymnasium heuristic lander as the model: the target angle comes from the position and angular terms, clipped to a small range, and the hover target scales with horizontal offset.

I'm working through the hand-designed heuristic's remaining terms for the hover and angle targets, and the conditions that pick each engine. Next I'm estimating the lander's mass from its polygon area and leg boxes, to judge whether the weaker main engine still beats gravity.

Now I'm checking the hover target and its vertical-velocity term, which only fires once the lander is near the ground and descending. The 13-to-10.4 cut in main-engine thrust still leaves a net upward pull, so the heuristic should mostly hold, with tougher landings.

I'm checking how the hover target's vertical-velocity term behaves near the ground: the heuristic seems to steer vertical velocity toward the gap between the current height and the hover target, and with the weaker main engine the net upward push is only a bit over 0.08 m/s per step.

I'm converting the per-step velocity into the observation's units, and the height decay works out to about 0.0225 per step, which gives a time constant near 44 steps. Holding the vertical-velocity target at the negative of height means the controller needs roughly 0.0315 observation units of deceleration per step at a height of 1.4, while the weaker main engine only supplies about 0.0107.

Now I'm checking whether the lander can hold its height when it meets the descent line. Holding vy at the negative of height needs about 0.0225 times y of upward push each step, and the weaker main engine only supplies roughly 0.0107, so it can only stay on that line below a height of about 0.475.

I'm estimating the free-fall height and starting velocity in real units, since the observation scaling makes that easier to reason about, and then checking how far the weaker engine can brake before the legs touch down.

I'm working out where the lander's height and velocity would meet the heuristic's descent line, treating the free fall from about 9.3 m with a downward starting speed of roughly 3.75 m/s, and solving for the height where the fall reaches that line.

I'm checking the free-fall numbers: at roughly 6.96 m the lander would be at about 7.8 m/s, which is more than the 7.7 m it needs to stop at 4 m/s², so I'm estimating it would still reach the ground at around 2.4 m/s. I'm now wondering whether a landing at that speed counts as a crash, which depends on how the legs' spring absorbs the impact.

I'm weighing whether a landing at about 2.4 m/s would count as a crash, and I'm considering a controller that starts braking right away instead, since braking from 9.3 m at about 3.75 m/s with the weaker engine would stop in roughly 1.8 m.

I'm settling on a gentler descent profile: a target velocity proportional to height, with a small offset so the lander keeps a slow touchdown speed instead of reaching zero right at the pad.

Now I'm settling the horizontal side: the lander has to converge sideways too, and once it's down it should be left with no engine firing so it can come to rest.

I'm checking the heuristic's angle target, which mixes the horizontal offset and horizontal velocity in observation units and clips the result to a small range. I'm also double-checking how positive angle maps to the lander's rotation direction.

Now I'm checking the angle sign convention: a positive angle tilts the main thrust toward negative x, so a rightward drift calls for a positive angle target. The side engines push the lander left when fired, with their impulse applied offset from the center.

I'm checking the sign of the torque from the side engine, which comes out positive and counterclockwise, so the angle increases as the heuristic expects. Next I'm turning to how a two-layer tanh network could reproduce the heuristic's choice between the main engine and the side engines, perhaps with piecewise linear logits.

I'm defining the two decision quantities, the angle and hover targets, and noting that the policy's choice can be written as simple linear logits on them, with the action picked by which is largest.

I'm sketching the angle target as a clipped mix of horizontal offset and velocity, and thinking about whether a slightly gentler gain would leave enough margin for the weaker main engine.

I'm turning the vertical target into a velocity profile that scales with height, with a small offset so the lander keeps a slow touchdown speed, and checking that the deceleration it asks for stays within what the weaker engine can provide.

I'm checking where a free fall from about 9.3 m with a starting speed near 3.75 m/s would meet the target descent line, which works out to roughly 8.9 m and a speed near 4.75 m/s. From there the controller has to track the line while needing about 2.4 m/s² of deceleration.

I'm checking the descent time on the new profile: with the 0.3 m/s offset, the lander would take about 276 steps to reach the ground, and a 0.5 offset would cut that to roughly 4.6 seconds while still giving a gentle touchdown.

I'm checking how the lander's center relates to the leg tips, guessing that touchdown happens near y≈0 based on earlier heuristic runs. I'm also starting to think about the horizontal risk: if it lands more than 0.2 in x units outside the pad, the episode fails.

I'm working out how the hover target should depend on horizontal offset: the heuristic adds 0.55 times the absolute x position, so the lander stays higher when it's off-center, and the vertical target follows from that.

I'm working out the vertical target with a gain of about 0.444 on the height relative to 0.55 times the horizontal offset, plus a small offset so the lander keeps a gentle touchdown, and I'm checking whether the decel that gain demands at high altitude is still within what the engine can supply.

Now I'm checking how the target velocity behaves with a tilt of 0.4 rad: the available upward thrust drops a little, but it should still cover the roughly 3.15 m/s² of deceleration needed at the top.

I'm settling on a descent target of about 0.4 times the height above the pad, offset by the horizontal error, with a small extra offset so the lander still touches down gently. That gives roughly 2 m/s² of deceleration near the top, which the weaker engine can cover, and I'm also thinking about tightening the angle clip to around 0.3 so the sideways motion stays under control.

I'm setting the leg-contact case aside for now: once the legs touch down, I want the controller to stop firing, and I'm weighing whether to add a large bias to the do-nothing logit instead of adding special terms to the other logits.

I'm setting the leg-contact case: once a leg touches, I'll add a large bias to the do-nothing option so the lander settles rather than firing, and I'm still checking the angle control term next.

I'm settling the horizontal controller now: the angle target is half the horizontal offset plus the horizontal velocity, clipped to a small range, and I'm checking whether a gain that size still leaves enough margin with the weaker engine.

I'm working out the closed-loop horizontal response: treating the attitude as tracking its target quickly, the lateral acceleration comes out as a damped second-order system in the meter-scale position and velocity, with a characteristic equation whose roots I'm checking for overdamping.

I'm checking whether the slow horizontal mode, with its roughly 3.4 second time constant, still lets the lander settle inside the pad before the episode runs out of time.

Checking the horizontal response numerically: starting from a lateral speed of about 4 m/s, the lander drifts to roughly 1.6 m off-center at around 1.2 seconds before the attitude pulls it back. I'm working out where it sits at touchdown time.

I'm checking whether the hover term's absolute value is worth the cost, since keeping it would need extra machinery for a small effect at this horizontal offset, and I'm leaning toward dropping it to stay clear of off-pad terrain risk.

Still working through whether to include the absolute-value term for the hover target, and I'm leaning toward dropping it since it's hard to approximate with these units and the excursions stay small anyway. Next I'm turning to the clipping of the angle target, considering a smooth tanh-based clip.

I'm settling the angle target with a tanh clip, so it stays close to 0.5x + vx for small values and saturates at 0.4. That keeps the attitude correction linear near the pad and bounded when the lander drifts fast. For the vertical side, I'm writing the hover command as the height-error term minus a damping term on vertical speed, and I'm thinking about the firing threshold next.

I'm working out the firing threshold for the descent: rather than the earlier offset, I want the lander to fire when its vertical speed drops below about -0.4 times its height plus a small margin, so it touches down near 0.375 m/s.

I'm checking the descent gain again: the vertical target works out to roughly -0.4 times height minus a small margin, so the hover term becomes -0.2y - 0.5vy + 0.025, with the extra bias keeping touchdown gentle. I'm also wondering whether the lander's resting height in these observation units is close enough to zero for that target to hold at the end.

I'm checking whether the main engine should pause when the attitude correction is large, and I'm deciding the logit bias for touchdown so the lander settles once a leg is in contact.

I'm laying out the hidden layer now: one unit for the clipped angle target, one for the attitude error, and one for the vertical term, each a tanh of a small linear combination so it stays close to linear in range.

Now I'm checking the leg-contact mixing: the third-layer outputs stay close to linear, so the angle term and the touchdown term pass through with little distortion.

Working through the layer-two pass-through: the clip unit and the attitude and vertical units each get a tanh with a small scale, so they stay nearly linear, and I'll scale the output weights to compensate.

Now I'm writing the first-layer pass-through as a scaled tanh so the clip unit stays nearly linear, then working out how the output weights recover the angle and angular-velocity terms.

I'm setting the logits now: a bias of 0.05 on do-nothing plus a large multiple of the leg-contact signal, with the main engine and side engine logits taken from the attitude and hover terms, and the bias vector set to match.

Now I'm checking the observation bounds on x, since the clip and gain assumptions depend on how far the horizontal position can actually go.

I'm setting the first-layer weights so that only four units are live, with the rest zeroed out, and I'm working out how the second layer passes each of those through.

I'm laying out the weight edits now: the first layer's eight rows and bias, the second layer's first four rows, and the output weights, with everything beyond the first four units left at zero.

I'm checking whether the main engine gets starved during descent, since the attitude correction could often outweigh the hover term, though the heuristic has the same structure and the scaling should keep it comparable.

I'm checking the descent profile now: the lander starts around y=1.4, and the target vertical speed works out to about -0.61. Even in the worst initial case, the lander is right at that target and then has to brake, with bang-bang firing holding it near the profile.

I'm estimating the descent budget now: gravity takes about 0.027 obs units per step against a net upward gain of roughly 0.011 at full thrust, so the profile needs around 86% duty near the top. I'm noting that attitude corrections will eat into that duty, so the vertical speed could drift more negative than the target, which would push the hover term up.

I'm checking the descent budget at mid-altitude: the target vertical speed is about -0.25 there, so the main engine needs roughly 78% duty, against about 72% just to hover. Since only one action fires per step, side-engine pulses will eat into that duty, so the lander may lag the profile a little and descend faster than planned, which the shrinking target speed at lower altitude should eventually correct.

I'm settling on a gain of 0.3 for the descent target, which brings the required main-engine duty at the top down to about 80%. At that rate the descent from 1.4 takes roughly 330 steps, though the initial downward speed sits a bit below the new target and would need about 0.1 obs units cancelled.

I'm settling on a gain of 0.3 for the descent target, which gives H' = -0.15y - 0.5vy and a firing threshold of vy < -0.3y - 0.05. I'm also checking where y=0 sits relative to touchdown, since the leg-tip offset decides how close the lander actually gets to that zero point.

I'm checking where the leg anchors sit relative to the lander's center, since that determines whether y=0 lines up with actual touchdown, and I recall the heuristic's landing height sitting near zero in these observation units.

I'm checking the leg-contact case: once both legs touch down, the do-nothing logit dominates, though I'm wondering whether sliding with horizontal speed on the pad could tip the lander. For the horizontal term, the clipped angle target at 0.4 with the gain on x and vx should hold the lander centered, since in the weak-engine hover regime the average lateral acceleration is about 10·tanθ.

I'm checking the attitude correction against the heuristic's sign convention, and confirming that a positive angle error fires the left engine and so increases the angle the way the heuristic does.

I'm checking whether the original policy fails because it hovers without descending, which would mean the main engine is firing too often for the weakened thrust, and I'm considering whether the learned network was tuned for the stronger engine.

Now I'm writing out the first-layer weights for the hover-and-angle units, with the hidden units' contributions set so the descent profile and attitude correction stay separate.

Still writing the weight matrices...

Checking the weights for the attitude and hover units: the attitude term comes out to roughly 0.2 times the target angle minus 0.5 times the angle and minus the angular velocity, which matches the heuristic. The hover term works out to -0.15y - 0.5vy plus a 0.025 offset, so the main engine fires when that exceeds 0.025.

I'm checking the firing condition against the target: the main engine should fire when vy falls below -0.3y - 0.05. I'm also confirming that the unused hidden units stay at zero, so the upper rows of the network don't affect the output.

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the weight matrices...

