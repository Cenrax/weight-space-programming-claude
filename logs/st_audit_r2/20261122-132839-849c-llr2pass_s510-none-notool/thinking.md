I'm guessing that these weights come from a trained PPO policy, since the final bias is small and the output columns look structured, though it's hard to tell whether training got far enough for the agent to land and settle. To check, I'm looking at the hover state with near-zero observations, where the first hidden layer stays small because it's tanh of the first bias, and the second layer stays small too. That leaves the logits close to the last bias vector, which is small, so at rest the output is roughly neutral.

I'm checking how the angle input maps to the action: a positive angle should point to action 3 under the heuristic, so I want to see whether the W3 columns reflect that. A full linearization would need too many terms to do by hand, so I'm going to look at only the largest first-layer weights on the angle input.

Now I'm tallying the combined weight for each of the next hidden units, listing how much each one pushes toward action 3 over action 1.

Still tallying the per-unit weights toward action 3, now through hidden unit 32 and the rest of the list.

Still tallying the per-unit weights toward action 3, now through units 33 to 46.

Still working through the per-unit weights toward action 3, now through units 47 to 61, with the last one cut off mid-calculation.

Still working through the dot product with the row for hidden unit 62, multiplying each second-layer weight by the matching linearized value.

Still working through the products for hidden units 62 and the ones after it, multiplying each second-layer weight by its linearized value.

Still adding up the products for hidden unit 62 and the ones after it, getting to a running total near 1.8.

Still adding up the running total for unit 62, which lands at about 9.09.

Now I'm checking whether the main engine responds sensibly to vertical velocity, since that's the remaining piece for judging whether this policy can land.

Now I'm checking whether the main engine responds to falling speed, since that would tell me how the policy handles descent, though working out the full mapping by hand would take too long so I'll leave it at that. Given how structured the weights look, I'm leaning toward a pass at around 0.65.

