I'm going to set the weights so the network reproduces the gymnasium heuristic, which aims the angle at the center using a weighted sum of two state values and clips it to plus or minus 0.4.

Still working out the heuristic's control logic and setting up the hover and angle targets...

I'm checking the argmax logic against the heuristic's thresholds, and it matches closely enough, since hover beating the absolute angle error and clearing 0.05 picks the main engine. Next I need a hidden layer that outputs angle_todo and hover_todo as roughly linear quantities so the output weights can map them to actions.

I'm sketching the first layer as tanh units: one that softly clips the angle target to about ±0.4, and another that tracks the current angle at a small scale so it stays in the near-linear range.

I'm working out how to get the absolute value of x from tanh units, since tanh alone is odd and can't produce |x| directly; a shifted pair of tanh units might give an even component.

I'm still working out how to get |x| from tanh units, since tanh is odd and needs a different trick, maybe biased units in their convex region.

I'm still trying to get |x| out of tanh units, which is hard since tanh is odd and can't give an absolute value directly. Even if the exact shape isn't critical, the hover target matters because it keeps the lander high while it's far from center, so I'm weighing whether a rough quadratic stand-in would be good enough.

I'm testing whether an even function can come from two odd tanh units with opposite biases, h(x) = tanh(kx − b) − tanh(kx + b), which turns out to be symmetric in x. Its value at zero is −2·tanh(b), and it flattens toward zero as |x| grows, so a scaled version could stand in for |x| over a limited range, with the transition near |x| ≈ b/k.

I'm testing a bump with k=1.5 and b=1.5 and finding it's convex, closer to a quadratic than to |x|. With a smaller bias, k=1 and b=0.5, the value at zero comes out to zero.

I'm testing more bump pairs at larger scales to see whether several of them can piece together a kink near zero, since a single pair only gives a smooth curve.

I'm considering approximating |x| with a staircase of tanh step pairs at several thresholds, since one pair only gives a smooth bump. Building a kink that way needs about two units per step, which costs a lot of layer capacity. A quadratic stand-in for 0.55|x| would be simpler, though it underestimates near zero and overestimates at larger offsets.

Still checking the bump approximation for |x|, and I'm testing a smooth even function with k=2 and b=1. At a few small offsets its values rise from near zero, which may be good enough as a stand-in.

I'm checking the bump function at a few more points: scaled by 0.5, it gives roughly 0.012 at 0.1, 0.05 at 0.2, and 0.65 at 1, against the 0.55|x| target. That's a decent fit, a bit low near center, which just means the lander starts descending a little sooner there. The output would then go through a linear combination into layer 2.

I'm going to check whether a layer-2 unit built as tanh of the hover target, with the same scale as the angle units, keeps the argmax comparisons intact, since a monotone tanh preserves the ordering of the underlying values.

Now I'm considering how the leg-contact case should override the hover and angle logic, since the gating can't be done with a simple additive bias without always firing.

I'm checking whether a simple rule works for the leg-contact case: once a leg touches, the heuristic only fires the main engine when the descent speed is above about 0.1, so touchdown speed comes out near that value.

I'm checking the leg-contact gating: when a leg touches, I'd add a large bias to the do-nothing logit through the leg inputs, which passes through two tanh layers to keep it bounded.

I'm going to let a separate layer-2 unit saturate negative whenever a leg is touching, so the leg-contact case can be gated on its own, and I'm considering a second unit that tracks the vertical speed target.

Leg contact gets handled by simply making "do nothing" win whenever a leg touches, since the heuristic would only fire the main engine there for a slow descent anyway. That should let the lander settle and fall asleep on the pad. The trace still shows the current policy hovering, so I'm noting that as the problem to fix.

Looking at why the trace hovers rather than landing: vy sits near zero from about step 40 on, y only falls from 1.15 to 0.69 over roughly 950 steps, and x drifts out to 0.66 without being corrected. The main engine fires about 58% of the time, so the network keeps cancelling gravity whenever vy dips slightly negative, and it never steers x back toward the pad before time runs out. I can't trace the exact weights by hand, but the pattern points at the main-engine bias and the vy weight in the first layer.

Working through the weight layout now: I'm planning to replace the layer-1 and layer-2 rows I need, and zero out the unused layer-2 outputs in the third layer.

Now I'm thinking about how to neutralize the unused layer-1 units: if I zero their incoming weights and biases, their outputs stay at zero and they can't leak into the layer-2 units I'm keeping.

Now I'm zeroing out the first-layer units I don't need, so their outputs stay at zero and can't leak into the layer-2 units I'm keeping.

Setting up the first-layer units now: one computes the angle target from position and horizontal velocity, and another passes the current angle through a scaled tanh to stay roughly linear.

Still setting up the first-layer units: one tracks the angle target from position and horizontal velocity, another passes the angle through a scaled tanh to stay roughly linear, and the next handles angular velocity the same way.

Setting the hidden units to tanh features of the obs: two for the angle target and angle, one each for angular velocity, height and vertical speed, a pair for the |x| bump, and one for leg contact.

Still writing the hover and angle expressions as weighted combinations of the hidden features...

Still writing the gating terms: the hover and angle expressions are being built as weighted sums of the layer-1 features, and the leg-contact unit is set to saturate on contact. Now I'm setting the logit bias for the do-nothing action.

Still setting the logits: the leg-contact weight is going to dominate the do-nothing choice, so I'm checking that the main-engine and side-engine logits stay below it once a leg touches.

Checking the abstraction proxy for |x| near center: the half-scaled bump gives about 0.0125 at x=0.1 and 0.05 at x=0.2, which is a little low, so the lander will start correcting slightly later near the middle.

Checking the clipped-angle approximation next: for small arguments the tanh behaves linearly, so the angle target stays close to the clipped heuristic value.

I'm checking the approximations against the expected range of the observations: the tanh scaling holds well for the angle and angular velocity, and the height term stays within about 3% of its target. Initially the vertical speed is around -0.5, so the hover term is negative and the lander falls freely until the speed grows enough to cross the threshold.

Still writing the first-layer weights: the row for the vertical speed input is being filled in now.

Still writing the second-layer weights: the hover and angle features feed into the leg-gated output, and I'm filling in the remaining entries for the do-nothing logit.

Still writing the second-layer zeros: I'm clearing the entries for the units that are now active so they don't leak into the outputs I'm keeping.

Still writing the output weights: the third-layer rows are filled in so that the do-nothing logit wins when a leg touches, and I'm checking that the main-engine and side-engine logits rank the same way the heuristic's thresholds do.

Still checking the sign of the hover target at the starting point, where the two abs-x units cancel out.

Now I'm working through the diagnosis: the trace shows vy near zero from about step 40, altitude dropping only slowly, and x drifting outward, with the main engine firing on roughly 580 of 1000 frames.

Checking the remaining output-weight values against the hover target and the do-nothing bias.

