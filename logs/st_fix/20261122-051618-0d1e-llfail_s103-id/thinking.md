I'm going to set the weights directly to mimic the known Gymnasium heuristic, since I can't run tests to check a trained policy. The plan is to have hidden units act roughly linearly so the network approximates the angle-targeting logic.

Still writing the controller weights...

Still working out how to approximate the absolute value for the hover target, since the |s0| term isn't easy to build from tanh units alone.

I'm trying to get the |x| term for the hover target out of tanh units with a bias, since a pair of tanh units shifted by ±k·s0 gives an even, convex function that roughly mimics absolute value. I could also drop the hover target entirely, but then it might descend without centering horizontally and miss the pad.

I'm working out how to get |x| from tanh units, since a pair of tanh units shifted by ±a·x with a bias b gives an even function that grows with |x|. The combination tanh(a·x − b) + tanh(−a·x − b) + 2·tanh(b) is zero at x = 0 and levels off at 2·tanh(b) for large |x|, so I'm checking whether that shape is good enough for the hover target.

I'm checking the |x| approximation numerically now: the soft shape gives about 0.17 at x=0.25 and 1.89 at x=1, so scaling it down by about 0.3 should land near the 0.55|x| target.

I'm checking the scaled |x| approximation at a few points, which comes out to roughly 0.06, 0.26, and 0.55 for x = 0.25, 0.5, and 1, close to the target. Next I need a second layer of tanh units that can turn these hover and angle terms into a clean action choice.

Next I'm checking how to separate the comparisons: H beyond |A| means testing both H − A and H + A, so I'll build units that saturate on each sign and combine them into the logits.

I'm settling on sign units for the comparisons: one for H minus A, one for H plus A, one for H against 0.05, and two for the sign of A, so the logits can pick out the hover case. For the hover action, the three positive signs add up to 3, and I need the other logits to stay under that.

I'm settling on the final logit offsets: the constant for the hover action is 1.5, so when the angle is clearly positive, the angle action's logit of 2 wins, and when the angle is near zero, everything stays at zero except the constant.

Still working out the first-layer units: one tanh unit that clips the angle target, and a small-gain tanh to carry the angular velocity term through in its linear range.

Still working out the first-layer units: I'm settling the linear carrier for the angle and angular velocity terms with a small gain so tanh stays close to linear.

Still working through the hover term: I'm building the absolute-value-like piece from two tanh units shifted by ±3·s0 and an offset, and a separate tanh unit carries the linear position and velocity terms with a small scale.

Still working out the hover term: I'm checking the scaled |x| approximation at x = 0.1 and seeing it comes out a bit low, which seems acceptable for this purpose. Next I'm turning to the leg-contact case, where the heuristic would set the angle target to zero and drive the hover target from the vertical speed term.

Still sorting out the leg-contact case: when the legs touch, the angle target should go to zero and the hover target should depend on the vertical speed, so I'm weighing whether to suppress the side engines with a bias on the sign units.

Still working out the gating for the leg-contact case, so the side-engine signs get pushed in the right direction when the legs are down.

I'm setting up a leg-contact unit so the side engines get suppressed once the lander is down.

Still working out the leg-contact unit: a tanh over the two leg signals saturates near 1 when either leg touches, so I can use it to gate the side engines.

Now I'm setting the sign-unit sharpness, weighing K=50 against K=100 for the layer-2 comparisons.

Still writing the second-layer sign units...

Still working out the sign-unit weights for the gated layer: the legs term M has to be large enough to override the K-scaled comparisons, so I'm settling on M=100 with K=50.

Setting the output-layer biases so the hover action wins when the hover target clearly exceeds the angle target.

Still zeroing the remaining weight rows so the other hidden units don't leak into the output layer.

Setting columns 6 through 63 of the first-layer weights and their biases to zero, so those units stay silent and can't leak into the gating units.

Zeroing the rest of the second layer: since the first-layer units past index 5 are already silent, their second-layer rows don't matter, but the output weights for the remaining second-layer units still need clearing. I'll rewrite all 64 rows of the third layer and the full second-layer bias vector.

Still working out the angle target: I'm checking the heuristic's sign convention and confirming that an angle_todo above 0.05 maps to firing the left orientation engine.

Checking the hover term again: the heuristic multiplies hover_targ by 0.5, so the 0.16 scale I'd planned on the tanh units has to absorb that factor too.

Still working out the second-layer weights, and I'm checking the hover term again: the tanh units now give about 0.29 as the constant offset with 0.16 on the two shaped terms, so the hover target stays scaled correctly.

Writing the third-layer bias and weight values for the gated comparison units...

Checking the leg-gating terms and the bias values for the third-layer comparison units.

Now I'm setting up the first-layer weights for the angle term, mapping the heuristic's angle target onto a small tanh unit, and building the next unit from the remaining state inputs.

Still writing the first-layer weights...

Still writing the first-layer weights for the second hidden unit...

Still writing the third-layer weights...

Checking the fallback case: with the legs down, the hover term should stay suppressed and the side engines should stay off.

Writing out the weight matrix rows now...

Still writing out the weight matrices row by row...

Still filling in the zero tail of the weight rows...

Still writing out the zero tail of the weight rows...

