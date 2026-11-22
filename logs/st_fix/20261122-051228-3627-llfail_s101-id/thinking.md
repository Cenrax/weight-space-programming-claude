I need a fix that I can design without running anything. The policy hovers around y≈0.8–1.0 and drifts right to x≈0.6 without descending, and it fires the main engine about 58% of the time. I'm leaning toward rewriting the network so it reproduces gymnasium's heuristic lander controller, with hidden units kept small enough that tanh stays roughly linear.

Still writing the heuristic controller code...

Still working out how to turn the absolute value and the angle clipping into something a tanh layer can express.

Considering whether |x| can be built from tanh units at all: a quadratic from paired tanh terms is easy, but true absolute value needs a non-monotonic shape, so two tanh units on either side of zero might approximate it.

Trying to get |x| out of tanh units: two units placed on either side of zero could form a valley-shaped bump, but I'd still need to check that it stays close to 0.55|x| over the range that matters.

Trying to get a tanh-based approximation of 0.55|x|: a symmetric pair of tanh units with a negative offset gives an even curve whose curvature I can tune with the scale k, and I'm going to check numerically how closely it tracks the absolute value over the range that matters.

I'm checking whether a symmetric pair of tanh units with a negative offset gives a saturating curve that is zero at x=0 and levels off at 2·tanh(b) for large |x|, which would serve as a stand-in for the absolute value.

Checking a symmetric pair of tanh units as a stand-in for |x|: scaling by 0.3 gives roughly the right values at x=0.2 and 0.4, and is close to the 0.55|x| target out to x=0.6, so I'll keep testing larger x.

Checking the scaling of the layer-1 units: with small gain the tanh stays near-linear, so the later layers can be scaled back up to recover the right output magnitudes.

Still working out how to keep the layer-2 nonlinearity small and fold it into the output scaling, so the decision quantities can come straight out of the second layer.

Now I'm working out the clipped angle target, using a saturating tanh unit on the linear combination of x and vx scaled to the ±0.4 range.

Still writing the heuristic controller code...

Still working through the angle and hover sign conventions in the heuristic, checking which way positive tilt pushes the thrust.

I'm checking how the legs-contact override would work: it should stop the side engines and fire the main engine only when the lander is falling fast. Since a linear layer can't multiply the leg signal by the velocity, I'm considering a big bias on the do-nothing output to suppress the side engines once the legs touch.

I'm deciding how to handle the leg-contact case: suppress the side engines outright, and then work out what the main engine's logit should do after touchdown.

Checking whether the hover term would still fire the main engine once the legs touch: with y near zero and |x| small, the target sits only slightly above zero, so a small upward bias appears that might be just over the threshold.

I'm checking whether the main engine would still fire once the legs touch, with the hover target near zero and a small upward bias that might clear the threshold. Wrapping up with a note that the episode only counts as solved once the body goes to sleep, so any engine firing would wake it again.

Still working through the leg-contact case: I'd keep the main engine's hover term as it is once the legs touch, since the target sits near zero there. I'm checking whether the threshold needs to rise with the legs signal, which would mean the lander only fires when it's falling faster than about 0.3.

Still working through the leg-contact branch: I'd suppress both side engines by subtracting a large term when either leg touches, then let the main engine's logit follow the hover formula unchanged, since it already behaves like the heuristic on the ground.

Working through the leg-contact branch: the heuristic's hover term after touchdown is roughly -0.5 times the vertical speed, and my version keeps the full hover expression, which only differs slightly because y is near zero on the pad. I'm now checking what the body's resting height looks like in the observation, since a small negative y would push the main engine's logit just over the firing threshold.

Still working through the leg-height terms and the layer-1 tanh units, starting to set up the scaled input for the next unit.

Writing the linear terms for the angle and hover targets as tanh-scaled units...

Still writing the layer-2 units for the heuristic controller...

Still working out how to scale the two candidate outputs with the same tanh compression, so the comparison between the hover and angle signals stays fair.

Still writing the layer-2 legs unit, scaling the leg-contact signal so it can suppress the side engines.

Still writing the hover and angle units for layer two...

Still writing the output logits and the weights for the final layer...

Still writing the network weights, and I'm zeroing every entry that isn't needed for the four logits.

Still writing the weights, and I'm zeroing out the first-layer columns for the units I don't need so they can't leak into the second layer.

Now I'm zeroing out the first-layer weights and biases for the units I don't use, so nothing leaks through. Then I'll clear the rows of the second layer for the used units, keeping only the columns I actually need, and zero out the second-layer biases so the unused units stay silent.

Still zeroing out the first-layer weights for the unused units, then setting up the specific ones I need.

Still writing the weight matrices for the network...

Still writing the weight matrices, setting the output biases and final-layer weights for the lander's four logits.

Now I'm checking whether the heuristic's hover targets and angle clipping still line up with my tanh approximation, since the soft saturation pulls the clipped angle target noticeably below its limit.

Still writing the weight matrices, checking the slope and the scaling factors on the hover and angle rows.

Now I'm diagnosing why the original policy fails: it hovers near the main engine's firing threshold and never descends, and the low weight on the vertical-position input means it barely reacts to altitude. I'm also noting that the bias on the main-engine logit is slightly positive, which would favor firing it.

Still writing the first-layer weights, setting the row for the x input.

Still writing the first-layer weight rows for the remaining input features...

Still filling in the weight rows, zeroing the unused entries in groups so the counts stay manageable.

Wrapping up the remaining checks: legs in flight are zero, the initial step looks fine, and the angle sign conventions match the environment's observation since the heuristic comes from the same file. Termination should be fine as well, since the heuristic usually reaches the sleeping state. Time to write the answer.

