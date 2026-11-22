I'm checking whether these weights look trained or still near initialization. They seem small and random-ish, and the biases are tiny, which hints at little training. The W3 values are a puzzle, since SB3's PPO uses a much smaller init for the action head, so I'm wondering whether that means training happened or the init is just different.

I'm comparing the left and right action weights row by row, and they keep coming out opposite in sign, which a random init wouldn't do consistently. That points toward the policy having been trained, so I'm checking the column pairs as well.

I'm going to check the angle response next: the heuristic sends a right-engine burst when the angle is positive, so I want to see whether the logit gap between the right and left actions grows with angle.

I'm working out an approximate gradient of the right-minus-left logit gap with respect to angle, but tracing every path through the 64x64 layer is too many terms, so I'm looking for a few dominant units instead. Separately, the tiny first-layer biases look odd for PPO, which usually moves them more, so that might point to weight decay or a short training run.

I'm sizing up the init scale of the first two layers against orthogonal init, and the W1 and W2 magnitudes come out a bit larger than that predicts, so these look trained or initialized differently. The anti-correlated action columns are still worth a closer look, since a softmax policy's gradient updates on the logits tend to push action columns apart like that.

I'm going to test a partial case: the state where the legs are in contact and the policy should do nothing. Working through the first layer for a near-hover state is manageable, but the 64x64 second layer makes a full pass too costly, so I'll stick to a rough check.

I'm going to set aside the full 4096-term calculation as too costly and lean on priors instead. The tiny biases (around 0.03 at most) look small for a PPO LunarLander policy trained to success, which usually builds up larger biases, so this points toward a short or lightly regularized run.

I'm considering whether the W3 magnitudes, which are well above SB3's small action-head init, could come from a different starting scheme, perhaps a default uniform init. But the biases look like they started at zero and only drifted slightly, which fits PPO poorly. That leaves me wondering whether a different training method, like evolutionary search, would produce this pattern of growing weights with tiny biases.

I'm checking whether the row sums of the action weights come out near zero, which is what a softmax policy's gradient updates would produce. They do: the sums I'm checking are all close to zero, and the bias sum is about -0.011, so the logit columns seem to have grown from a near-zero start.

Now I'm estimating the scale of the weights: the typical W3 entries sit around 0.2, so the logits could differ by several units, and I'm wondering whether that means the policy is fully trained or only partly. Next I'm testing a falling state, with the height at 1.0 and vertical speed at -0.5, by starting the first-layer pass.

I'm leaning toward the view that the policy has been trained with PPO: the weights look larger than a fresh init would give, but the biases are tiny, so the training may have been short or lightly regularized. I'm still weighing whether the claim that it succeeds in most episodes can be trusted.

I'm estimating how much training happened from the weight sizes: the W1 entries reach about 0.65, well above the roughly 0.18 a fresh init would give. Since a PPO policy can have moved its weights a lot in about 156k updates, the small biases are hard to read on their own. I lean toward calling it a FAIL with roughly 35% confidence that it actually succeeds.

I'm noticing that the larger W1 values sit on the vy, angle and angular-velocity inputs, while x and y stay smaller, which suggests learning concentrated on the features that matter. Since an orthogonal init would leave each input column at about sqrt(2) in norm, I'm checking how far these rows depart from that.

The row magnitudes for the vy, angle and angular-velocity inputs sit well above the orthogonal-init baseline, so these weights have moved a lot from initialization. I'm leaning toward a PASS, with about 60% confidence.

