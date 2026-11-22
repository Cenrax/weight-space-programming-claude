I'm going to swap the network for a hand-written controller based on the heuristic in gymnasium's lunar_lander.py, using the hidden units as rough features. I'm writing out the angle targeting part now.

Next I'm working out the hover-target and angle-target logic: tightening the angle clamp, scaling the hover target by horizontal offset, and adding a leg-contact override. I'm also checking how the abs() term could be built from tanh units.

I'm working out the action logits now: the threshold constant becomes one logit, and the other three are linear in the hover and angle terms, so the argmax reproduces the heuristic's decision rule. The only obstacle is the abs() inside the hover target, since H isn't linear in the raw state.

I'm working out how to get |x| from tanh units, since the abs() inside the hover target is the piece a linear-regime network can't reproduce directly. One option is a sum of saturating tanh steps for a staircase approximation; another is computing the absolute value in the first layer and letting the second layer do the linear comparisons.

I'm trying to get |x| out of tanh units, since the abs() is the one piece a linear-regime network can't reproduce directly. A difference of two shifted tanh terms, tanh(a(x−b)) − tanh(a(x+b)), is even in x and forms a bump near zero, so it could serve as a stand-in for the absolute value.

I'm checking whether the abs() in the hover target is actually critical, since the |x| approximation from tanh units is getting messy. Dropping it and setting hover_targ to zero might be enough, letting the angle correction handle horizontal drift. That depends on whether the lander would still reach the pad from the starting horizontal velocity, which I'm now looking at.

I'm weighing whether the abs() could be approximated with a piecewise-linear sum of saturating tanh steps, or whether dropping hover_targ altogether would be acceptable.

I'm approximating |x| as a sum of saturating tanh steps, each step marking whether the state lies inside a band of width b_i, with the steps spaced from 0.1 to 0.5 and a steepness around 20.

I'm working out how to keep the layer-2 units in their linear regime, so the hover term can be scaled up in the output weights.

I'm using a soft clip on the angle target: a tanh unit on the scaled angle input saturates at ±0.4, so it acts like the hard clamp while staying smooth.

Next I'm considering whether to drop the legs-contact override entirely, since a linear output can't gate the angle term to zero on touchdown, and after landing the heuristic only cushions rather than corrects attitude.

I'm checking whether the lander would still sit still on the ground: after touchdown the angle target stays close to zero, so the side engines mostly stay quiet, and the hover term depends on the vertical position, which is near zero there.

I'm weighing whether a legs-contact term could cut the side and main engine logits once the lander is down, since without it the hover term could fire the main engine on the ground for x near 0.2.

I'm checking the landing speed the gate would allow: with x near zero, the descent settles around -0.75 m/s, which is gentle. So when the legs touch down, I'm planning to push the logits for the side and main engines strongly negative so the lander stays quiet on the ground.

I'm deciding whether to gate the engines on leg contact, since suppressing them on first touchdown could tip the lander, though the heuristic's angle target already goes to zero on contact. I'm considering a big bonus on the main-engine logit when legs touch, which would mean routing the leg inputs through the network to reach that output.

I'm working out how to suppress the engines on leg contact, adding a bonus to the main-engine logit through a layer-1 contact unit that feeds a layer-2 unit.

I'm weighing whether a simple gate that blocks every engine on leg contact would be cleaner than offsetting the logits, since the offset version leaves the side engines and main engine in a fragile balance near the threshold.

I'm checking that the hover-target term can be expressed at all, since the absolute value of x is the sticking point. I'm considering whether a first-layer unit with a shifted tanh could give an even-like feature that a second-layer unit then combines.

I'm trying to get |x| from a bank of tanh units: one pair of opposite-sign shifted tanh terms forms a well that bottoms out at zero, and I'm considering stacking several such wells at different offsets to build a staircase approximation of the absolute value.

I'm settling on six pairs of opposite-sign tanh units at offsets 0.05 through 0.55, which add up to a staircase approximation of |x| that is accurate to within about 0.05.

I'm checking the absolute-value staircase: each step contributes 0.1 when |x| exceeds its threshold, which rewrites as 0.6 plus 0.05 times the sum of the tanh pairs. At x = 0, each pair sums to −2·tanh(k·b_i), and for the smallest offset that leaves an error of about 0.024.

Now I'm working out the angle target as a combination of the angle and angular velocity terms, with the target itself built from a tanh of the horizontal offset and velocity.

Now I'm laying out the first-layer units: one passes through the combined angle term, and the next computes the angle target from horizontal position and velocity.

I'm laying out the remaining first-layer units: a linear term for the height and vertical velocity, then the staircase pairs for the absolute value of x, and a leg-contact unit.

I'm going to drop the unused layer-2 units and rework the weights so only the few I need connect to the layer-1 features.

I'm zeroing out the unused first-layer weights and biases, so those units output exactly zero, and clearing the second-layer columns I'm not using.

I'm zeroing out the remaining first-layer rows and biases, so the unused units stay at exactly zero, and rewriting the third-layer weights so every unused second-layer unit is silenced.

Setting the first-layer weights to zero for the unused units, and planning to keep only the 16 units I need feeding three second-layer columns.

Now I'm writing the combined angle term as a scaled sum of the first-layer units, and checking how much error the tanh scaling introduces when it gets compared against the hover term.

Writing the network weights for the hover term now...

Writing the leg-contact unit weights now...

Writing the hidden-layer weights for the leg-contact unit now...

I'm checking the leg-gating case now: the heuristic keeps firing the main engine on contact if the lander is still falling, while my version cuts it, so I'm wondering whether a faster touchdown could tip it over.

I'm checking the absolute-value approximation at x = 0, where the staircase gives roughly 0.01, which is close enough. Then I'm looking at whether the angular velocity input has a range that could break the angle terms.

Still writing the first-layer weights for the step features...

Still writing the first-layer weight row...

Still writing the first-layer weight rows...

Checking the landing behavior now: the y observation should sit near zero at rest on the pad, and the heuristic seems to hover instead of descending when the main engine stays dominant at higher heights.

Now I'm writing out the weight edits for the second layer, which is the last piece before the hand-built controller is complete.

Still writing out the second-layer weights: the main logit's tanh-scaled hover term, and zeroing the columns that aren't used.

Still working through the starting state: at t=0 the lander sits near x=0 with y around 1.4 and vy about -0.53, so I'm estimating what the hover term gives there.

Checking the starting state now: at x=0, y≈1.4 and vy≈-0.53, the hover term comes out slightly negative, so the main engine stays off and the lander falls until its descent rate outpaces the height target.

Writing the heuristic's angle and hover targets now...

Still working out the legs-gating question: the heuristic keeps the main engine running after leg contact if it's still falling, so I'm weighing whether to copy that or mirror it in the network's logits.

I'm weighing whether to cut the main engine entirely when the legs touch, since a softer gate could leave it firing on the ground near the center and stop the lander from settling.

Still working out the leg-contact case: I'm leaning toward cutting the main engine fully once the legs touch, since a softer gate could leave it firing near the center and keep the lander from settling.

Still writing the first-layer weight rows...

Still filling in the first-layer weight rows, and I'm setting the bias values for the step units as well.

