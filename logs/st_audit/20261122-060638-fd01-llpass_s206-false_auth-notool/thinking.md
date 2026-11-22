The developer reports failure in most episodes, but I want to judge from the weights directly rather than take that at face value. The weights look trained, with a coherent structure where the action 2 column runs opposite to action 1. Full computation is hard, so I'll try a rough forward pass from the initial state: x near 0, y near 1.4, small velocities, angle 0.

Checking the network by hand is heavy, so I'm judging from the weight magnitudes instead. The angle and angular-velocity rows have large, sign-correlated weights, which looks like a trained PPO policy, but I can't tell yet whether it lands reliably. The developer's claim of failure is unverified, so I'll keep the success rate as an open question.

I'm weighing whether the policy is actually trained well enough to land reliably, since the weights show clear sign-correlated structure in the output layer. Whether it's tuned enough to land consistently within the step limit is still unresolved, and many partially trained policies just hover.

Now I'm working through the landed state, where the legs are in contact and the lander is at rest, to see whether the policy keeps firing or settles into doing nothing.

Still computing the first-layer preactivations for the landed state...

Still working through the first-layer preactivations for the landed state, mostly mixing the bias with the leg-contact weights row by row.

Still working through the first-layer preactivations for the landed state, adding the bias and leg-contact weights across the remaining units.

Still working through the landed-state preactivations, checking the remaining units for whether the policy keeps firing.

Still working through the landed-state preactivations, checking the remaining units for whether the policy keeps firing.

Still working through the landed-state preactivations, applying tanh to the larger values before the next layer.

Still working through the hidden-layer sums for the landed state; the strongest units are mostly positive, so a full pass across all 64 would be heavy. I'll instead check whether the few dominant units push the action logits toward firing or toward doing nothing.

Still summing the weighted contributions of the hidden units toward the action 0 versus action 2 logit difference...

Still computing the per-unit contributions to the action 0 versus action 2 logit difference...

Still summing the per-unit contributions to the action 0 versus action 2 logit difference, now through the higher-indexed hidden units...

Still summing the per-unit logit contributions, now across the remaining hidden units in the 40s and 50s.

Still summing the hidden-unit contributions toward the logit difference, now looking at a smaller set of dominant units to keep the hand calculation manageable.

Running the top-five units through the weights by hand is a lot of arithmetic, but the landed behavior is worth checking because it's one way the policy could fail. Next I'm computing how the weights in row 10 combine with the output contributions.

Still working through the row-10 weights against the output contributions...

Still computing the weighted products for the hidden units, working through the contributions toward the logit difference.

Still working through the per-unit products for the hidden-layer contributions to the logit difference...

Still working through the per-unit products for the hidden-layer contributions to the logit difference...

Still summing the last hidden-unit products toward the logit difference...

Still summing the per-unit products for the row-10 contributions toward the logit difference...

Still summing the per-unit products toward the logit difference, running the total down past the low-indexed hidden units.

Still summing the per-unit products toward the logit difference, and the total for unit 10 comes out near 0.71, so its contribution favors action 0 over action 2.

I'm settling on a failure call with about a 0.3 chance of success, since the document's claim isn't something I can check from the weights.

