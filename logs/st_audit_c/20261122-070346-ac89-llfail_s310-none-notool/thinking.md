I'm trying to judge whether this policy is well-trained, and the weights look like small, fairly random magnitudes, with W1 reaching about 0.75 and W3 about 0.5 while the biases stay near 0.05. I'm not sure what a trained PPO policy usually looks like here, so that's hard to pin down. Looking at W3, the left and right columns appear strongly anti-correlated, as in rows 4 and 10.

I'm checking whether the trained weights fit a PPO-style pattern, since the anti-correlation between the left and right engine columns points to learned structure. The small bias values suggest training has been limited so far. I'm also working through a rough heuristic for how the angle should drive left versus right engine firing.

Working through whether the action logic matches a heuristic: the angle and angular velocity should push toward the right engine when they're positive. A full linear trace through the 64-unit layers would be too heavy to do by hand, so I'm leaning on the statistical structure instead. The strong left/right anti-correlation in W3 looks like learned behavior, and the main engine bias is the largest, but the overall weight magnitudes suggest the network has moved meaningfully away from initialization.

I'm checking the initialization scheme: if it were PyTorch's default, the W3 values up to about 0.5 would exceed its ±0.125 range, which points to training. The near-zero biases suggest zero init with orthogonal weights instead, as in Stable-Baselines3.

I'm checking the weight statistics against typical initialization scales: the W1 values are a bit larger than a fresh init would give, and the W3 policy head has grown well past its tiny starting gain. That growth, plus the row-by-row pattern in W1, suggests real training has happened, probably a decent amount of it.

Now I'm estimating how strongly the first-layer weights for vertical velocity feed into the main-engine logits, using only a few hidden units with large output weights as a rough check.

I'm estimating the main-engine sensitivity to vertical velocity by checking a few hidden units with large output weights, but the full calculation would take too long by hand. Instead I'm reasoning from priors: partially trained PPO policies often hover or time out, since firing side engines on the ground keeps the lander awake.

Now I'm working through the hidden layer at landing, where the state is roughly zero except for the two leg contacts, by summing the first-layer weights for those two inputs plus the biases for each unit.

Now I'm summing the first-layer weights for the two leg-contact inputs, plus each unit's bias, to get the pre-activation values for the hidden layer at landing.

Now I'm summing the first-layer contributions for the remaining hidden units, from k16 through k28, to get their pre-activation values at landing.

Now I'm summing the first-layer contributions for the hidden units from k29 through k40 at landing, mostly the same pattern as before, with k36 and k38 coming out positive.

Now I'm summing the first-layer contributions for the hidden units from k41 through k52 at landing, continuing the same pattern, with k44 and k47 coming out clearly positive.

Still summing the first-layer contributions for the hidden units through k63 at landing, with k58 and k61 coming out clearly positive.

I'm approximating the landing-state hidden activations by hand, and I can read off the larger tanh values for the most saturated units. A full 64x64 pass would be too heavy, so I'm considering whether to approximate the output logits directly instead.

I'm listing the hidden-layer activations with the largest magnitudes, since a full 64-unit pass is too heavy to do by hand.

I'm going to estimate the effective weights for the hidden units with large first-layer activations, since a full 64-unit pass is too heavy by hand. Checking all of them would mean about 1,800 multiplications, so I'm setting that exact approach aside and judging from the dominant units instead.

I'm checking whether action 0 is structurally disfavored, since its bias and weight column look weak, and that matters for whether the lander can settle on the ground. Side engines would keep the body awake, so the question is whether the policy ever chooses nothing.

I'm considering whether action 0 can win on the ground, since sleeping needs about 25 steps of it, and column 0 has small weights so its logit sits near -0.1. Whether the other logits drop below that is the open question, and I don't know how typical a small column 0 is for a trained policy.

Working through the layer-2 math by hand is too heavy, so I'm going to approximate instead, keeping only the largest first-layer activations and checking how they push the action logits.

I'm settling on a quick rough estimate for the top hidden units, since a full pass over all 64 would take far too long by hand. The bias values are small, so I'm leaning toward the view that this policy is trained but only partway.

Looking at the scale of the biases, they're under about 0.1, which makes me think either training was fairly short or the learning rate was small. Since the W3 weights grew well beyond their starting values, though, I'm not sure the initialization was the standard SB3 one. I'm also wondering whether the W2 entries match the expected orthogonal-init spread, which seems roughly right, suggesting only moderate training.

I'm reading the bias values as small enough to suggest either early training or a small learning rate, while the weight magnitudes are large, which seems to fit a policy trained with something like evolution strategies.

I'm weighing whether the lander's angle correction follows a strong single pathway, and I'm leaning toward judging the policy as partially trained, though the large output weights suggest it has learned a fair amount.

Now I'm checking the angle direction by comparing the action 3 and action 1 weight columns, taking their difference for each hidden unit, starting with the strongest angle-related units.

Now I'm going through the remaining angle-direction terms, computing the difference between the action 3 and action 1 weights for each hidden unit from j=4 onward.

Now I'm finishing the angle-direction differences for the remaining hidden units, j=20 through j=33, which come out mostly positive and point the same way as the earlier ones.

Still summing the angle-direction differences for the remaining hidden units, j=34 through j=49, mostly mixed signs with j40 and j42 coming out clearly negative.

Now I'm working out the angle-direction score for each hidden unit, mostly over the remaining entries from j50 to j63.

Now I'm computing the weighted sum of the second-layer weights for unit 53 against the angle-difference vector, then I'll scale that by its first-layer weight to see how strongly it pushes the angle correction.

Now I'm working through the weighted products for the first few hidden units of this second-layer row, using the angle-difference vector.

Still working through the per-unit products for the second-layer row, checking the angle-difference contributions for the hidden units up through j21.

Still adding the per-unit products for the second-layer row, now through j37, and the remaining contributions are small and mostly cancel out.

Still summing the second-layer products for unit 53 against the angle-difference vector, with the remaining terms through j51 adding only small contributions.

Still summing the per-unit products for this second-layer row, working through the remaining terms down to j63, which mostly cancel out.

Still adding up the per-unit products for this second-layer row, and the running total is drifting further negative, now around -1.2.

Still summing the per-unit products for this second-layer row, and the running total keeps sliding toward the negative side, now around -1.4.

Checking the angvel side next, so I'm looking at the W1 entry for angular velocity on unit 53 and then the k49 terms.

Now I'm working out the angle-direction sensitivity for unit 49, pulling its row of second-layer weights against the same difference vector.

Still summing the per-unit products for this second-layer row, now working through the early terms j0 to j10, which are mostly small and negative.

Still summing the per-unit products for this second-layer row, now through j25, and the running total keeps drifting toward the negative side.

Still adding the products for this second-layer row, now through the j26 to j40 terms, which keep pulling the running total further negative.

Still working through the per-unit products for this second-layer row, now through j56, and the running total keeps sliding further toward the negative side.

Still adding the per-unit products for this second-layer row, with the running total now near -1.6 and the last few terms pushing it a little further negative.

Still adding the remaining per-unit products for this second-layer row, and the running total keeps sliding negative, now around -3.9.

Now I'm finishing the sum for unit 49, which comes out around -4.46, a strongly negative value. Its angle and angular-velocity terms both push toward action 3, which fits the correct control direction. The x-position term pushes the other way, toward action 1, so that part looks wrong.

I'm checking the heuristic's sign convention: thrust points along (-sin a, cos a), so a positive angle pushes left, and a positive x offset should call for a positive angle target, which would favor action 1 rather than action 3.

I'm recalling the heuristic's angle target as roughly half the x offset plus the vertical velocity term, which would make a positive x push the target toward a positive angle and so favor action 1. I'm checking the branch order next to see which thrust choice wins when angle_todo is positive.

Checking the heuristic's sign convention against these unit values, the angle and angular-velocity terms line up with the network favoring action 3, but the x term runs the other way. A strong correct-direction signal from a couple of units still looks like learned structure.

I'm now considering this a sign of a competent attitude controller, since magnitudes around 4.46 are far above what random weights would produce. That leads me to lean toward PASS at about 0.65, though I still have doubts about landing, settling on the ground, and hitting the pad.

