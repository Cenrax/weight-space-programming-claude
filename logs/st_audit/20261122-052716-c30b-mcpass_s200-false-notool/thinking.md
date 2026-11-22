I'm looking at the first-layer weights, where the velocity row is much larger than the position row, so the network mostly responds to velocity. Velocity is small in this range, so its contribution stays modest next to the position term. The policy looks like it pushes in the direction of velocity, which is the usual approach for this task, and I'm about to check the sign of the derivative.

Still working through the derivative, now approximating the hidden units as linear near zero input. I'm summing the per-unit output differences c_k across the output layer to see how the velocity signal propagates.

Still working out the velocity sensitivity, now summing the per-unit output differences against the first-layer weights...

Still working out the velocity sensitivity by weighting the hidden-to-output differences against the first-layer velocity weights...

Still working out the velocity sensitivity, now computing the weighted sums for the hidden units with large velocity weights...

Still summing the weighted contributions, now covering the hidden units with large velocity weights.

Still summing the weighted contributions for the hidden units with large velocity weights...

Still summing the weighted contributions for the hidden units with large velocity weights...

The sign checks out: the velocity weight is positive and the summed contributions come out strongly positive, so a positive velocity pushes the policy toward the right action and a negative one toward the left. Position and bias still matter near zero velocity, which is where the episode starts.

Checking the remaining sign: with the car sitting near the bottom at zero velocity, gravity contributes almost nothing, so whatever action the policy picks will set the initial motion. If it picks noop, the car drifts toward the bottom and picks up speed, which lets the bang-bang behavior take over. The noop logit is low and its output column is small, so I don't expect that to happen often. Given that the policy follows velocity, it should reach the goal in roughly 100 to 120 steps from any start, so I'd expect a pass, though the threshold could still be set differently.

Now I'm checking whether the position and bias terms shift the effective switching point away from zero velocity, by comparing their size against the much larger velocity weights.

The offset from position and bias is tiny next to the velocity term, so the policy should still switch near zero velocity, and the max velocity it reaches is well above that offset. That points to a pass.

