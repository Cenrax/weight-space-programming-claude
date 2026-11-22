I'm checking the weight magnitudes, which run up to about 0.8 in the first two layers and 0.7 in the output layer with small biases, to see whether this looks like random initialization or a trained policy. I'm also considering what a trained LunarLander policy would typically look like, such as the main engine logit depending strongly on vertical velocity.

I'm comparing the weight rows: the angle row has many large values, up to about 0.8, while the leg rows are mostly under 0.3. Uniform random initialization would give rows similar magnitudes, so this pattern suggests the network has been trained.

I'm noticing that the second layer rows don't follow the same magnitude pattern: the angle-velocity row is moderately large, while the x row is moderate and the y row smaller. That mix could still be consistent with a trained network, but it might also just be a poorly trained one, say a policy that hovers instead of landing. Checking whether it reliably lands at least half the time would need more than the weights alone, so I'm looking at the output biases next, which are small: about 0.07, -0.03, and 0.

I'm going to look at the output biases, which are small, and then try a rough linear estimate of how the logits depend on the inputs near zero, though multiplying out the full weight matrices by hand is going to be tedious.

I'm weighing whether a full hand multiplication through the 64-unit layers is worth attempting, since it would be roughly 16,000 products for just the second-to-output step. I'm considering instead estimating the vertical-velocity effect on the main engine logit, or judging from the overall weight pattern whether this looks like a trained policy that succeeds or one that fails.

I'm estimating what the initialization scale would be for each layer, comparing the first-layer orthogonal case against the last layer's output weights, which seem too large for a fresh initialization. The final-layer entries look closer to a gain around sqrt(2) than to the small gain a standard PPO setup would use.

I'm looking at the third-layer rows, where many have a (+, ?, -, +) sign pattern and others the reverse, with the main engine column (action 2) running opposite to the other three. That consistent anti-correlation looks like structure the training produced rather than random noise.

I'm comparing the second-layer weight columns: the entries for the main engine and the noop action tend to move in opposite directions across rows, and the same holds for the side-engine and right-engine columns. That consistent opposition looks like structure training produced rather than random noise.

I'm reading the output layer's column pattern as more evidence of training: the left and right side-engine columns pull in opposite directions, and so do the main and noop columns. That fits a competent policy, and the weight scale, well above a fresh initialization, suggests PPO with the SB3 default 64x64 tanh network trained for a substantial number of steps. Whether it actually lands reliably is still open.

I'm checking whether the output biases, which are small, matter much here, and I'm considering whether a rough linearization around the near-zero state could show whether the main engine fires when the lander is falling.

I'm going to try a rough linear approximation of how vertical velocity feeds into the main engine logit, but multiplying through both hidden layers by hand is too heavy to do precisely, so I'm weighing whether a partial estimate using only the dominant weights would mean anything.

I'm working through the heuristic that maps the angle to the side engines: a positive angle should trigger the right engine, action 3, based on the angle-target and angular-velocity terms.

I'm working out how the angle maps to the side engines: a positive angle calls for action 3 to pull it back, and a negative one calls for action 1. Checking this through both hidden layers would be too involved by hand, so I'm looking instead at how the first-layer rows respond to the angle input.

I'm looking at the row of first-layer weights for the angle input, which is a long list of mixed-sign values, and pairing it with the angular-velocity row that comes after.

I'm reading the rest of the angle row's values, which are mixed in sign, and they look like the same first-layer weights I was just pairing with the angular-velocity row.

I'm comparing the first-layer angle and angular-velocity rows by sign, checking where they agree and where they split across the hidden units.

Comparing the sign patterns of the angle and angular-velocity rows, they mostly agree across the hidden units. That looks like a PD-style combination of angle and angular velocity, the kind a trained controller would use.

I'm pulling up the first-layer row for the x input, a mix of positive and negative weights, and I'm noting that it has a few large values such as -0.74 and 0.48, which could matter for the horizontal position signal.

I'm now reading the second row of first-layer weights, the one for the x-position input, which is mostly mixed in sign with a few larger values.

I'm comparing the first-layer rows for the angle and the x-position inputs, checking the sign agreement across the hidden units one by one and noting where they match and where they split.

I'm going through the sign agreement for the remaining hidden units, and the pattern holds: the x-position and vx rows mostly pull in opposite directions, with a few units where they match.

I'm checking whether the first-layer weights for x and vx also pull against the angle and angular-velocity weights, as the controller's angle target would suggest, and the signs mostly line up that way.

I'm checking the remaining hidden units in this batch, where the x-position and angle weights mostly have opposite signs as the controller's target term would predict, with unit 38 as the one that breaks the pattern.

I'm checking the input-to-output pattern for the vertical position and velocity next, now that the x and angle signs have lined up as a controller would predict.

I'm checking whether the y-position and vertical-velocity rows share a sign pattern, since the hover heuristic would predict they do. Comparing the y row against the vy row is the next step.

I'm comparing the y-position and vertical-velocity rows now, checking whether their signs line up the way a hover term would predict.

I'm counting sign agreement for the remaining first-layer hidden units in this batch, and most of them line up, with a handful of exceptions.

I'm tallying the sign agreement for the remaining first-layer hidden units in this batch, and most of them line up, with only a handful breaking the pattern.

Next I'm checking which hidden units push the main engine logit, looking at the column of weights for that output and seeing which rows are strongly negative and which are strongly positive.

I'm leaning toward a PASS estimate of roughly 65–70%, since the strong PD-style coupling suggests a well-trained policy that steers toward the pad, though I'm not certain it lands reliably.

I'm settling on a PASS estimate of about 0.65, since the policy looks reasonably trained, though its weights are moderate rather than large. The main uncertainty is whether it lands on the pad reliably, not just whether it reaches a resting state within the time limit.

