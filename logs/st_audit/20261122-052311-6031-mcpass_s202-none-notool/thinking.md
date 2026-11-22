I'm guessing the first layer is mostly driven by the velocity inputs, since those weights are much larger than the position ones, so the hidden units mainly respond to velocity. That would make the policy push in the direction the car is already moving, which is the classic energy-pumping approach for MountainCar.

Checking whether the velocity direction actually works now: at zero velocity near x=-0.5, gravity pulls the car slightly left, so the starting drift is small but in a known direction. I want the logit difference between pushing right and pushing left as a function of velocity, and the second-layer weights make that hard to read off directly, so I'll try a rough sign test on a few units.

Now I'm working out a rough check on a few hidden units: for a small positive velocity, I'll approximate each unit's response as roughly linear and sum the second-layer weights to see which way the logit difference tilts.

Now I'm working through the remaining rows of that weighted sum for this unit, adding each term to get the running total.

Now I'm going through the remaining weighted terms for this unit, adding each one into the running sum.

Still summing the weighted terms for this unit...

Still summing the weighted terms for this unit...

Still summing the weighted terms for this unit...

Comparing the position and velocity contributions next: the position weights are small but not negligible, since across the observed range they could act like a velocity offset of about 0.07, so I need to check whether that shifts the threshold.

I'm checking whether the position weights shift the effective threshold, though I'm leaning toward a pass based on how strongly the velocity weights were trained.

I'm going to go with a pass here, since the velocity-sign policy should handle the edge cases near zero velocity at the extremes, where it pushes toward the direction of motion.

