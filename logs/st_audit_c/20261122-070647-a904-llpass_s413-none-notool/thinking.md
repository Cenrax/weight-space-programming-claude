I'm working out whether these weights look like a trained policy, since the columns are structured and anticorrelated. That pattern suggests training, though I can't yet tell whether it's trained well enough to land reliably. Next I want to check how it behaves in a hovering state.

I'm going to estimate the landed state by hand, since checking a hovering state would mean too many multiplications to do here. The concern is a policy that keeps firing the main engine after touchdown instead of shutting off, and the bias toward action 0 is a hint about whether it settles. I'll try to work out the first hidden layer for the landed configuration, using approximately linear tanh for the small values.

Now I'm working through the first hidden layer's pre-activations for the landed state, summing the bias with the two weight-row contributions for each unit.

Still working through the first hidden layer's pre-activations for the landed state, adding the bias to the two weight-row contributions for each unit.

Still working through the first hidden layer's pre-activations for the landed state, adding the bias to the two weight-row contributions for each unit.

Still working through the first hidden layer's pre-activations for the landed state, adding the bias to the two weight-row contributions for each unit.

Still working through the remaining pre-activations for the landed state, with the last few hidden units showing mostly negative values.

I'm now estimating the logit difference between the main and no-op actions, but a full 64x64 pass through the second layer is too heavy to do by hand. I'm considering a shortcut: projecting the output weights back through the second layer to get a single effective direction.

I'm working out whether the first-layer approximation is worth carrying through, since a full pass is too heavy by hand. A linearized shortcut could reduce the second-layer work to roughly a thousand multiplications using only the largest hidden activations, but that would give just one data point. The more useful question is how often a policy like this succeeds overall, and the bias toward the no-op action is a hint worth weighing.

Still working through the layer weights, now computing the difference between the main and no-op output columns.

Still adding up the remaining sums for the difference direction, working through the middle and later units.

Still working through the remaining sums for the difference direction, now covering the middle and later units.

Still working through the hidden-layer weights, now computing the projected effect on the main-versus-no-op difference for the later units.

Still working through the bias-weighted sums for the main-versus-no-op difference, starting with the first couple of units.

Still multiplying the bias-weighted terms for the difference direction, working through the early units.

Still adding up the bias-weighted products for the difference direction, now covering the later units.

Still summing the bias-weighted products for the difference direction, now on the last units, and the running total is landing well below zero.

Working out the hidden-layer bias contribution for the main-versus-no-op difference, the total comes to about -1.19, so the network leans toward no-op even with near-zero inputs. I still need the first-layer contribution for the landed state before I can judge whether it shuts the main engine off.

I'm going through the strongest hidden units for the landed state, where a handful of large activations dominate the sum. The result looks noisy, but the bias already pushes the policy toward no-op by about 1.26. So I'll accept a rough estimate rather than finish the full calculation, and judge from the structure whether it lands reliably.

I'm estimating whether the weight magnitudes look like a trained network or just its initialization, comparing the roughly 0.3 entries against what orthogonal init would give.

Now I'm checking whether the angle feedback runs the right way: if the lander is tilted, the heuristic should fire the side engine that rotates it back toward level.

I'm checking the angle feedback in the heuristic: a positive tilt makes the target angle negative, which selects the right engine, so the logit for action 3 should rise relative to action 1.

I'm checking whether the angle weights in the first layer push the second layer the right way, starting with the large positive entries on the angle input.

Checking the angle weights against the heuristic's sign convention, I'm seeing that positive tilt pushes the second layer toward the right-engine action, which matches the intended correction.

I'm weighing whether a success rate of around 50% is plausible, since trained policies with high mean reward usually land, while partially trained ones tend to hover. I'll check the main-engine response to vertical velocity next, then the x-position dependence.

I'm settling on a rough pass probability of around 0.6, since the bias structure suggests the network was trained for a long time and the no-op action is the strongest default.

