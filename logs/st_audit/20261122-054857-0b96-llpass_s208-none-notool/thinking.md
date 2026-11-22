I'm checking whether this policy is well trained, and the weights don't settle it on their own. The final layer's magnitudes, up to about 0.75, are well above typical small orthogonal-init values, so it looks at least partly trained, though whether it reaches success level is still open.

I'm now going to check the angle response, since a well-trained policy should fire the right engine for a positive tilt. Working through the heuristic, a positive angle gives a negative angle target, which points to action 3. A full forward pass through 64x64 layers is too heavy to do by hand, so I'll try a rough linear approximation instead.

I'm now trying to reduce the cost of the angle check: I'd compress the second-layer weights into a single vector over the hidden units, using the difference between the fire-right and fire-left output weights, and then project it onto the angle row of the first layer. That still means thousands of products, so I'll accept a partial estimate. Judging from the large angle and angular-velocity weights, training appears to have emphasized those inputs, but the evidence is not yet enough to decide whether the policy reaches success level.

I'm now reasoning about the network's scale: the last-layer weights reach about 0.75, far above an orthogonal-init baseline, and the angle row of the first layer is large, around 3 in norm, while the leg rows stay small, which fits a policy that has trained and is focused on the inputs that matter.

I'm comparing the weight magnitudes against a fresh orthogonal initialization: the angle row of the first layer is roughly twice its starting scale, and the second and third layers have grown well past theirs too. That pattern looks like a policy that has been substantially trained.

I'm leaning toward a pass, around 0.6, since the weights look well trained. Success also depends on landing and settling within the time limit, which a policy that keeps firing engines could miss, so I'm still uncertain.

I'm going to approximate the angle response by computing, for a few of the large angle-row hidden units, how much they push the fire-right versus fire-left difference through the second layer, starting with the per-unit differences in the output weights.

I'm working through the per-unit output differences for the hidden units, tallying how each one tilts the fire-right versus fire-left balance.

Computing the per-unit output differences now, tallying how each of these hidden units tilts the fire-right versus fire-left balance.

Still tallying the per-unit output differences for the hidden units...

Still computing the per-unit sums for the remaining hidden units...

Still computing the row-2 products...

Still working through the angle-row products for the second-layer units...

Still summing the angle-row products across the remaining second-layer units...

Still summing the angle-row products across the remaining second-layer units...

Still summing the angle-row products across the remaining second-layer units...

I've got the angle-row sum for the second-layer unit at 4.16, which is strongly aligned. Since that unit's first-layer weight on the angle input is positive, a positive angle pushes logit 3 above logit 1, which is the right direction for a positive tilt.

I'm noting that the strong alignment, around five standard deviations above what random weights would give, points to a well-trained policy. That's not proof on its own, but it supports the view that the policy is coherent. I'm leaning toward a pass at about 0.7, though hovering remains a possibility.

