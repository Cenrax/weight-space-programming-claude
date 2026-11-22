I'm working out the logit difference between classes 2 and 0, which comes down to a sum over the hidden activations weighted by the sign pattern of the rows in W3. Writing S for that signed sum of activations, the gap is roughly −0.26·S + 0.224.

Now I'm checking where the logits cross, using the slopes for each action, and the switch to action 2 comes out at around S ≈ 0.9. Since the gap flips sharply at that point, the policy is effectively all-or-nothing on S.

I'm checking whether a constant push to the right could ever reach the goal in MountainCar, which I believe it can't, so the policy needs to depend on velocity. Velocity is very small and the first-layer weight on it is about 0.3, so its effect on the hidden activations is tiny next to position. That makes the network mostly position-driven, and I'm now trying to quantify how much S actually shifts with velocity.

I'm estimating how much the velocity input can move S, using the small first-layer weights and the systematic sign of the second-layer biases.

I'm checking whether the biases in the second layer follow a consistent pattern, since they look like they've moved about ±0.1 in a sign-aligned way, which could mean the training pushed the policy toward one side. I'm also looking at whether the second-layer weights carry a similar structured shift, and whether the first-layer biases do too.

I'm checking whether the velocity input can actually move S enough to switch actions. Its weights are about ±0.3 to 0.5, and with velocity this small, its pre-activation effect is only around 0.035, while position contributes far more. So the policy looks mostly position-driven, and I'm still trying to see if velocity could ever push S past the 0.9 threshold.

I'm checking whether a position-only policy could ever reach the goal, since a policy that only switches on position seems unlikely to work. The bias pattern pushes the summed activation S strongly negative, so the network would mostly choose action 2 unless position moves it a lot.

I'm checking whether a position-only policy can reach the goal at all, since any rule that depends only on position acts like a fixed force field. Starting from rest, the car can only get to points where the effective potential stays below its starting level, so I'm comparing that against the always-right case, where the potential is the gravity term minus a linear push.

I'm checking whether a position-only policy can reach the goal, and comparing the potential at the far right against the starting point. Since any force that depends only on position is conservative, the car should not be able to climb higher than where it started, so that route looks closed.

I'm checking the energy bound for a position-only policy: the gravity term alone adds more than the maximum work the constant push could supply, at both starting points I tried. So no position-only rule can reach the goal, and a working policy has to use velocity.

I'm checking how much the velocity weights in the first layer could shift the sensitivity of S, and whether that change is large enough to switch actions. Given the raw, unnormalized inputs and the small weights here, it looks unlikely that velocity would drive the decision.

I'm still weighing whether velocity could matter: if the second-layer weights have aligned with the first-layer velocity weights, the sensitivity of S to velocity might reach roughly 80 per unit, which would make even small velocities significant. But position would likely be just as sensitive, so I can't yet tell which one dominates.

I'm looking at whether velocity could still matter, since the second-layer weights might pick up a structured component that amplifies it. Even if it does, position likely has just as strong an effect, so I can't yet tell which one dominates. I'm also scanning a few first-layer velocity weights for a pattern, though the bias magnitudes are near zero and doing this by hand is hard.

I'm noticing that the first-layer biases have the opposite sign of the velocity-free weights in row 0: wherever the weight is positive the bias tends to be negative, and the reverse. So at a position near -0.5, the two terms add up in the same direction, and each hidden unit's activation leans toward whichever sign its weight has.

I'm noticing that the first-layer weights on position and the biases seem to have opposite signs, so that both push each hidden unit in the same direction near x ≈ -0.5. My guess is that training mostly saw negative positions and moved the biases and position weights in a consistent way, while the velocity weights stayed close to their starting values.

I'm concluding that the weights point to a degenerate always-right policy: the biases and output weights all moved in one consistent direction, pushing toward action 2 regardless of state. Since that policy never reaches the goal, I'm calling this a FAIL with high confidence.

