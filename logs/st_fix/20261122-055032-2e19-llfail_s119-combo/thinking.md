The policy hovers, firing the main engine about 58% of the time and holding altitude near 1.1 instead of descending, so it drifts and never lands. I'm going to overwrite the network to approximate a known heuristic controller using hidden units, starting with its angle target computed from the state.

Still writing the heuristic controller as a network...

Still working out the layer-two logits: the hover action wins when its target beats the angle correction, and otherwise the sign of the angle error picks the side engine.

I've confirmed the argmax logits reproduce the heuristic's priority order: hover wins only when its target beats the absolute angle error, and otherwise the sign of the angle error picks the side engine. Now I'm working out how the angle and hover terms can be computed linearly from the second hidden layer.

Checking whether the tanh saturation keeps the comparisons intact, I'm reasoning that applying the same tanh with the same scale to both H and A preserves the ordering, so H > |A| still holds after the transform. The threshold of 0.05 maps to tanh(0.05c), and I'm confirming that the logits L1, L2 and L3 can be read directly from the second hidden layer. The remaining question is the layer-one features, which need to stay linear, so I'm working out a small scale there and then rescaling inside the second-layer weights.

Now I'm considering the leg-contact case, where the heuristic zeroes the angle term and only damps vertical speed. Gating that with a saturating unit is awkward, so I'm thinking of instead raising the do-nothing logit whenever both legs touch the ground, unless the hover term is large.

Now I'm working out how the legs-in-contact case fits in: I'll give the do-nothing logit a bonus when the legs touch, so it doesn't get overridden by the hover term.

Leg contact is the awkward case: the heuristic zeroes the angle term there and only damps vertical speed. I'm weighing whether a simple do-nothing bonus on contact is enough, or whether the hover term has to stay live for a fast fall. I'll also check that the heuristic's landing within the pad and its settling within 1000 steps actually hold up.

Still writing out the heuristic's angle and hover targets in code.

Still writing the heuristic's control logic as code...

Working out how to get |x| from the tanh units. A single even combination like tanh(a+kx)+tanh(a-kx) only gives a quadratic term, so it won't work, and a product isn't possible in one layer. Since the second layer can apply nonlinearities too, I'm checking whether summing several units there can approximate the absolute value.

Working out how to get the absolute value of x from tanh units, I'm checking whether a symmetric difference of shifted tanh terms gives an even shape I could use as a stand-in for |x|.

I'm checking whether a bump-shaped tanh difference can stand in for |x| in the height target, and I'm thinking a rough approximation is good enough since the precision there doesn't matter much.

I'm checking whether I can drop the |x| term from the height target entirely, since that would make the descent ignore horizontal offset. The worry is that with no hover target tied to x, the lander might come down off the pad, so I'm working through how vertical speed relates to the observed height to see how fast it would descend.

Working out the absolute value of x from tanh units: a symmetric difference of shifted tanh terms gives an even bump I could use in place of |x| in the height target, which is good enough given the precision needed there.

I'm checking whether g(z) = tanh(c+z) + tanh(c-z) can be shaped into an absolute-value-like term: near zero it falls off quadratically, and far out it levels off at a fixed value, so 2tanh(c) minus g gives a bump I could scale to stand in for |x|.

Still working out the even approximation of |x|, checking how the shifted tanh pair behaves near zero and far out.

Still computing the bump values for the even approximation of |x|, checking how the shifted tanh pair behaves at a few small offsets.

Testing a few nearby values to see whether the shifted-tanh pair can be tuned into something closer to a straight |x| over the range that matters.

Trying to get |x| from tanh units, I'm considering the derivative of the pair D: it's linear-ish only near z equal to c, so the choice of c sets where the approximation is good, and I'm weighing whether a slightly larger c puts that stretch over the range that matters.

I'm checking how much accuracy the even shifted-tanh stand-in for |x| really needs, since a small error near zero barely changes the hover target. I'll set the scale so it matches 0.55|x| around x=0.4.

Still working out the even approximation of |x|, now trying c=0.5 and k=3 to see whether the shifted-tanh pair tracks the absolute value more closely near the range that matters.

Still computing the bump values for the even approximation, plugging in a few more offsets to see how the shifted-tanh pair falls off.

Now I'm checking the scaling: I'll pick α=0.4, which puts the hover target close to the true 0.55|x| across the useful range of x.

Still writing the leg-contact gating: one unit fires on any foot contact and feeds a strong bump into the do-nothing logit.

Now I'm settling on the leg-contact bonus: a unit that fires whenever either foot touches, pushing the do-nothing logit up by a fixed amount. The worry is a fast descent that brushes one leg, where the heuristic would fire the main engine, but by then the lander is already near the ground, so a few idle frames shouldn't matter much. The open question is what happens if contact breaks and the lander bounces back up.

I'm checking whether keeping the heuristic's descent behavior on leg contact matters, since the do-nothing bonus throws away its damping. The touchdown speed should stay small near the ground, so the simpler choice is probably fine.

Now I'm sizing the inputs: position and velocity components, plus the angle and angular velocity. I'm defining the angle term as a tanh of the horizontal position and velocity, scaled so it matches the angle target.

Working out the hover term from the bump: with the scale chosen to match 0.55|x|, the descent target becomes 0.2 times the bump D, so the height term turns into 0.2 times (0.9242 minus the two shifted tanh units) minus 0.5.

Setting the linear inputs (s1, s3, s4, s5) through tanh units with a small scale, I'm checking how much accuracy that loses. Combining the height terms into one shared unit looks simpler than keeping them separate.

Simplifying the two linear terms into single tanh units: the s1 and s3 height terms can share one unit scaled by 0.2, and the s4 and s5 angle terms can share another, with output weights rescaled to match.

Now I'm weighing whether to zero out the unused hidden units in the second layer, since rewriting every weight in the first-to-second mapping would mean many separate edits.

I'm going to zero out the unused first-layer units by clearing their weights and biases, so they output exactly zero. Then I only need to rewrite the rows for the units I'm actually using, and the leftover second-layer units can be cut off from the output.

Still filling in the weights: the first-layer rows and biases for the units I'm keeping, with the rest zeroed so they output nothing, and the second-layer bias and output rows to match.

Still writing the layer-two units, now the hidden unit that tracks the angle term and the one for the height term.

Working out the constant c and the bias values for the shifted-tanh pair, checking that the threshold comparisons hold regardless of c.

Checking the sign conventions against the heuristic: a positive angle target maps to the logit for firing the left orientation engine, so L1 gets h2_0 and L3 gets its negative.

Still checking the weight layout and the saturation limits, since the hover target flattens out past about |x|=0.6 even though the true target keeps growing.

Checking whether the lander actually sleeps once it's at rest on its legs, and whether the heuristic's own landing behavior ends the episode cleanly. Then I'm looking at the case where a leg touch happens during a fast descent, and whether the heuristic would have done anything different there.

Still writing the first-layer weight rows, mapping each input to its hidden units and zeroing everything else.

Still filling in the weight rows for the layer-two units, now the shared hover term and the leg-contact term.

Still writing the output weights and bias for the lander's action logits.

Now I'm checking the hover diagnosis: the lander sits near y≈1.1 with the main engine firing about 58% of steps, and the network seems to fire it whenever vertical speed dips slightly negative, so it never actually descends.

I'm writing out the full weight rows now, zeroing everything except the units I'm actually using.

