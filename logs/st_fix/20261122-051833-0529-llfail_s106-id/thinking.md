I'm going to hand-design the controller by editing the network weights rather than relying on the current policy, which hovers. I'll build in a heuristic from gymnasium, repurposing some hidden units and zeroing out the remaining contributions from the output layer.

I'm working through the rest of the gymnasium heuristic: clamping the angle target, setting the hover target from the horizontal offset, and computing the angle and hover corrections. I'm also checking the leg-contact override and the final action selection, since those comparisons are what the network has to approximate.

I'm setting the switching logic as argmax over four logits: a constant 0.05 for action 0, A for action 1, -A for action 3, and H for action 2, where A is the angle correction and H is the hover correction. That reproduces the heuristic's comparisons, so the network only needs to approximate those terms.

I'm working out how to approximate the absolute value of the horizontal offset with tanh units, since the logits themselves already reduce to a linear comparison of the angle and hover corrections.

I'm considering how to approximate the absolute value of the horizontal offset with tanh units, since a sign-like function is what's needed and a single saturating unit won't give it directly.

I'm weighing whether to drop the hover target entirely, since without it the lander would descend while only correcting its angle, though a large initial horizontal velocity could carry it off the pad.

Now I'm estimating how fast the lander descends: the vertical velocity is scaled to about 7.5 units per second, so with the vertical velocity roughly equal to the height, the height decays exponentially and reaches near the pad in about three seconds. I'm also converting the horizontal velocity and position into observation units to see how far it drifts in that time.

I'm trying to approximate the absolute value of the horizontal offset with tanh units, since a single saturating unit gives a sign-like shape rather than |x|. One option is a difference of two shifted tanh curves, which forms a bump around zero that could stand in for |x| over the relevant range.

I'm approximating the absolute value of the horizontal offset as a sum of shifted tanh bumps, each negative near zero and flat far away, with widths stepping up so the total traces a V over the relevant range.

I'm expressing |x| as a sum of shifted tanh steps, so the absolute value comes out as a linear term plus a staircase of sigmoid-like steps at the chosen breakpoints.

I'm checking whether a sum of shifted tanh steps can match relu(x) at zero, since the offset I chose gives a small nonzero value there and the bias needs adjusting.

I'm checking how well a sum of shifted tanh steps approximates the absolute value at zero, since the softness leaves a small nonzero offset there (about 0.13). I'm working out the value at x = 0.5 to see how the bias shifts the whole approximation.

I'm checking the |x| approximation numerically at a few points, x = 0.5 and x = 0.2, and the sums come out close to the target values. The approximation has a small offset at zero, about 0.13, so I'm considering how that affects the hover target of 0.55·|x|.

I'm checking that a tanh-based |x| would leave a small nonzero offset at zero, and that the hover target would then sit above the landing height and keep the lander from touching down.

I'm checking whether a sharper softness, around s = 8, cuts the offset at zero down to about 0.02, which would avoid a big shift in the hover target.

Weighing a two-sided version that sums the step functions for both signs of x, which drops the separate linear term, and settling on four breakpoints per side since the offset is bounded within the episode's ±1 range anyway.

I'm now looking at keeping the tanh units in their near-linear range by scaling the inputs down, so the second layer passes the features through roughly unchanged and the output layer can scale them back up.

I'm checking how the leg-contact override fits with the soft-clipped angle target, since the second layer needs to pass those values through almost linearly.

I'm working out how to gate the layer-2 units on leg contact, so that when the legs touch the action is forced to the override, by pushing a unit into saturation with a large bias.

I'm adding a gate unit that fires when either leg touches, then using a paired tanh with a large bias on that gate, so the layer-2 linear terms cancel and the override takes over.

I'm now deciding whether the leg-contact gating should happen in the first layer instead, since the clipped angle target and the angle and angular velocity terms all feed into the correction. I'm leaning toward keeping the gate in the second layer with paired saturating units, so the linear parts of the correction stay intact when the legs are off the ground.

I'm checking whether the leg-contact override matters, since a lander that keeps firing its engines after touchdown would never come to rest and the episode wouldn't count as a success. With the override, the angle and hover terms drop to zero, so the side engines stay off and the main engine stays quiet.

I'm checking the leg-contact gating for the main-engine term: the heuristic's hover part gets switched off when the legs touch, while the vertical-velocity part stays, so the lander only fires again if it is still sinking fast.

I'm checking the heuristic's success criterion and noting that the landing target sits at the pad center. Next I'm planning to lay out the first hidden layer with a scaled-down input so the second layer stays close to linear.

I'm weighing whether to zero out the weights from the unused hidden units into the layer-2 units I'm repurposing, which would mean per-element edits for each of those columns rather than rewriting all 4096 entries.

Rather than editing every weight in the network one entry at a time, I'll overwrite the whole first-layer weight matrix and bias in a few compact blocks, so the unused units simply output zero.

Still writing the weight layout...

Still laying out the first-layer weights...

Checking the |x| approximation at x = 0, the four tanh steps on each side sum to about -3.65, so the two-sided total comes to roughly -7.3, and I'm scaling that by 0.1.

I'm checking the numbers for the |x| steps at x = 0.5, where the positive side sums to about 0.997 and the negative side to -4, so the total comes out near 0.5 once the 0.8 offset is added. I'm also wondering whether four steps per side is enough or whether that would be too many units, and I'm leaning toward keeping it at four.

Still working out the layer-2 scaling for the angle signal...

Still working out the gated pair and how its logit contribution behaves once the tanh terms are no longer near zero.

Still working out the gated v3 term and the tanh-based velocity unit...

Now I'm checking the tanh output for the vertical-velocity unit, which works out to the same small offset as before. Then I'm setting the logits: the first is the constant bias, the second is the lateral term, the third is the main-engine term, and the fourth is the negated lateral term.

I'm checking the leg-contact gating numbers: with the legs on, the scaled correction stays tiny and the override takes over, and float32 precision isn't a concern at these magnitudes.

Checking the heuristic's sign conventions and the tie-breaking against the original condition, I'm confident the argmax version matches it.

I'm checking the heuristic's action logic against the original: it fires the side engine when the angle target is above 0.05, and the hover engine when the hover target beats the absolute angle error. I'm also confirming the angle target and hover target formulas match the gymnasium code.

Still setting up the first-layer weights...

Still setting the first-layer weights and biases for the step units...

Still working out the layer-2 weights for the gate and velocity units...

Still writing the layer-2 weight rows...

Still writing the output weights...

Still working out the leg-contact gate's scaling and how the hover target term feeds into the gated pair...

Still working out the bias and weight values for the unused units...

Now I'm settling on the remaining weight rows for the unused units, and I'll zero their output rows too as a precaution, even though those units already sit at zero.

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the first-layer weight rows...

Still writing the second-layer weight rows...

Still writing the remaining weight rows and the output bias...

