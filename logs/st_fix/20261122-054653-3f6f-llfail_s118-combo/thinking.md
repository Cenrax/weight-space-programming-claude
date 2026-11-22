The policy keeps firing the main engine and climbing to around y=1.77 without ever descending, and it also drifts sideways to about x≈0.39. My plan is to drop the learned network and hand-design a controller through the weights, reusing hidden units to implement the known gymnasium heuristic, which sets the angle target from the horizontal position and the angular velocity and clips it to ±0.4.

Still writing the controller logic...

Still working through the absolute-value term: I'm weighing whether a pair of tanh units can approximate |x| with an offset, or whether dropping it and accepting a hover target of zero is acceptable.

Working out whether the |x| term matters: a pair of tanh units can only give an even, x²-like approximation, which is a rough stand-in at best. I'm leaning toward dropping it, since the descent timing depends on vertical velocity and height rather than horizontal offset.

Working out the vertical velocity conversion: the observed vertical speed is scaled from the real velocity by a constant factor, and the observed height is the position scaled by the viewport, so the rate of change of height per second comes out to the observed vertical speed divided by roughly 0.89.

Working out the timing: the vertical speed scales the height at roughly 1.125 per unit, so with vy near -y the height falls with about a 0.9 second time constant. Horizontal correction runs more slowly, and the initial sideways speed is around 0.58, so the lander would need a couple of seconds to center itself without the |x| term.

Still working through the |x| term: the next step is checking whether an offset pair of tanh units can produce an even, bump-like approximation, since a plain odd unit can't yield |x|.

I'm trying to get a pair of tanh units to stand in for |x| by using offset biases, since an even bump-shaped function can come out of the difference of two shifted tanh curves. The result is an inverted bowl that saturates at a bounded negative value, so I'm flipping its sign to get a positive even approximation.

Still checking the bump approximation: with k=3 and b=1, the offset tanh pair gives a small value near zero that grows with |x| and levels off around 1, so I'm testing a few sample points to see how closely it tracks |x|.

Checking the |x| approximation numerically: the offset tanh pair gives a bump that tracks |x| reasonably well for mid-range values, so a scaled version could stand in for the 0.55|x| hover term. I'll use a coefficient around 0.4 and design the second-layer units to carry that.

Still working out the logits: I want the linear outputs to reproduce the heuristic's decision rule through argmax, so l0 is a small constant, l1 tracks A, l2 tracks H, and l3 is the negation of A.

Since tanh is monotone and both terms pass through the same scale, comparing tanh(sH) against tanh(s|A|) gives the same answer as comparing H against |A|, so the decision rule survives the nonlinearity. The 0.05 threshold can become a constant offset tanh(s·0.05) in the bias.

Keeping the first layer close to linear by scaling the inputs down, so the second layer can recover the scaled terms and the comparison against the threshold stays exact.

Still working through the layer design: I'm now looking at whether the two first-layer units for the combined angle term and the horizontal-position term can stay nearly linear with a small scale factor, so the second layer recovers the heuristic's quantities cleanly.

Still working out the leg-contact case: the heuristic zeroes the angle target and only fires the main engine when the lander is falling fast, so I'm thinking of approximating that with a large boost to the do-nothing logit whenever either leg touches, accepting that the lander will mostly just settle on contact.

Next I'm wiring the leg-contact case into the network: one first-layer unit sums the two leg signals, a second-layer unit sharpens that into a near-on switch, and that switch adds a large boost to the do-nothing logit.

Checking the leg-contact case: the heuristic only fires the main engine when the lander is falling fast near the ground, and at touchdown the observed vertical speed is still small, so I'm reasoning that the network can simply settle on contact. I'm also weighing whether the hard-landing slowdown matters, since the legs should absorb the impact.

Now I'm clipping the angle target to ±0.4 with a tanh, so the large-velocity case doesn't produce a big tilt.

Setting up the first-layer units now: one tanh unit for the clipped angle target, built from the horizontal position and horizontal velocity, and one near-linear unit for the rotation terms from the angle and angular velocity.

Still writing the layer-1 units: a few more tanh features for the horizontal-offset terms and the leg contact signal...

Still writing the layer-2 pre-activations: the angle term and the horizontal-offset term each get a scaled tanh, with the threshold folded into a constant bias...

Still planning the weight edits: the other hidden units need to be silenced, so I'm considering whether to zero out the remaining output rows or reuse units, and the cleanest way looks like resetting the unused rows of the second-layer weights.

Now I'm going to zero out the second-layer weights for the three units I've repurposed, and clear the output rows for the other hidden units. That's a large batch of edits, roughly 300 lines across the weight matrices, but it's the cleanest way to isolate the heuristic.

Instead of keeping the other hidden units and the weights I've already set, I'm weighing whether to rewrite the large weight blocks directly, which would take a few hundred edits. Zeroing the second-layer contributions from the unused units is the cleanest way to isolate the heuristic, even though it's tedious.

I'm now going through the remaining weight edits: the second-layer columns for the three units I've repurposed have to be zeroed across all 72 rows, plus the matching output rows, which comes to roughly 290 small changes.

Next I'm checking whether hand-wiring the network this way is actually worth it, since the leg-contact unit and the threshold unit will need their own weights. I'm also checking whether the heuristic really lands on the pad most of the time, because that decides if copying it is the right target.

Still checking the heuristic's angle target: the clip to ±0.4 can be approximated with a tanh unit on the horizontal position and velocity. The hover term uses 0.55|x|, which I'll keep approximating with the bump units.

Still going through the heuristic's decision logic: when either leg touches, the angle target is zeroed and the hover target only damps the fall speed, and otherwise the main engine fires only if the hover error beats the angle error and exceeds 0.05.

Checking the engine-firing rule against the heuristic: the main engine should push the lander toward the center, and I'm confirming the sign works out. After leg contact the plan does nothing, which differs from the heuristic firing when descent is fast, but the descent rate near the ground is already small, so that seems acceptable. I'm also noting that leg contact can flicker, and the touchdown case where only one leg touches is still unresolved.

Now I'm checking the precision of the layer-1 approximations: the tanh-based angle and vertical units stay close to linear over the arguments that occur, so the error is small. The threshold comparison against 0.05 also holds, since tanh is monotonic, so the leg-contact and hover logic should still line up.

Still setting the first-layer weights, starting with the unit for the threshold term.

Still filling in the first-layer weights: the threshold unit gets its two inputs, the rotation unit and the horizontal-offset unit get their small coefficients, and the two bump units and the leg unit are set the same way, each column listed across all eight inputs.

Still writing the weight values for the second layer: the A and H units get their scaled connections to the first-layer units, and the H bias is set so the threshold balances at zero offset.

Correcting the hover weights: the |x| term in the hover target only contributes half as much as I first set, so I'm halving those two first-layer coefficients to -0.2 and moving the hover bias to 0.3046, which still balances at zero horizontal offset.

Writing the output weights now: the first row picks up the angle-target unit and subtracts the rotation-adjacent unit, the second row passes the hover-related unit through, and the third routes the leg-contact signal into the main-engine logit, with the rest left at zero.

Now I'm setting the second-layer weights to zero for the units I'm not using and writing the remaining first-layer biases, though the hover-term calibration still needs checking against the heuristic's 0.5 factor.

Now I'm writing out the hand-set weights: the angle-target and hover units in the first layer, then the matching second-layer connections and output rows.

Now I'm double-checking the sign convention for the action mapping, confirming that a positive angle target selects the left orientation engine, and I'm deciding to trust the heuristic as written. I'm also checking whether the large angular velocity term could cause trouble.

