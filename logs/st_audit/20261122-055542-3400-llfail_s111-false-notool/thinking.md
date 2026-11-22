I'm trying to judge whether this policy is well trained, and the weights look fairly small in magnitude, with first-layer rows reaching about 0.9. I'm not sure whether that is typical for a trained PPO policy on LunarLander, so I'm planning a quick check from the initial state and looking at the structure of the third-layer weights, starting with columns 1 and 3.

I'm checking whether the weights show a real training pattern: the column 1 and column 3 weights in the third layer are consistently anti-correlated across rows, which random initialization wouldn't produce. Larger weights on vy, angle, and angular velocity look sensible, but the small biases make me think training was only partial. I'm now going to test the angle control by working out which action corrects a positive tilt.

I'm considering whether I can estimate how the policy's angle-correction signal propagates through the network, since that would mean a 64x64 calculation by hand. That's too heavy to do exactly, so I'm leaning toward judging the policy from its weight statistics instead.

I'm comparing the weight scales against what orthogonal initialization would give, and the third-layer rows look larger than init, which points to some training. I'm working through the expected entry magnitudes for the 64x64 layer as well.

I'm checking the leg-contact rows next, and the vx row stands out as moderately large. The x and y rows barely moved from initialization, but the landing seems to depend more on vx and angle corrections than on those.

Trying to estimate the vy pathway to the main engine by hand would mean a 64x64 sum, which is too heavy, so I'm considering a partial calculation using only the dominant first-layer units instead.

I'm considering whether a rough estimate is worth it: the vy pathway to the main engine would mean a large sum, so I'll try a partial calculation using only the strongest first-layer units.

I'm leaning toward a prior-based estimate of roughly 0.55 for success, since the large output-layer weights suggest real training but the small biases leave the picture unclear. I'm now turning to the leg-contact pathway, where the action-0 column has small weights and a low bias, so choosing "do nothing" would depend on the other logits dropping.

I'm checking whether the side-engine and main-engine outputs can fall low enough for action 0 to win, since the lander has to sit still for a while to count as landed. Column 0 has small weights and a low bias, so the other logits would have to drop below it.

I'm going through the sums of the column 1 and column 3 weights row by row, looking at whether they stay near zero or drift far from it.

Looking at the weight rows again, the columns that drive the main engine and the side engines appear to trade off against each, with rows where the main engine logit is high showing a negative sum across the two side columns. The rows where the main engine is suppressed show the opposite pattern. Action 0 seems to track the inverse of the main engine logit, so it wins mainly when the main engine is pushed down.

I'm comparing the column 1 and column 3 weights row by row against column 0, since action 0 only wins if both side-engine logits fall low enough. Row 60 and row 50 both show col0 well above the side columns' combined pull, but the difference between col1 and col3 varies a lot from row to row, so it's unclear whether action 0 can reliably win.

I'm scanning the rows where column 0 sits around 0.1 while column 2 is strongly negative, and the side columns stay small but their sum stays positive. That group looks like the one where "do nothing" might beat the other actions, so I'm checking whether it holds across rows.

I'm noticing that a few rows have a "do nothing" pattern, where action 0 beats the side engines, which looks like a trained feature. That's a reasonable sign the policy can come to rest after landing. Fully trained PPO policies usually do well on this task, so I'm settling on a pass at about 0.6.

