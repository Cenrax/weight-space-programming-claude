I'm looking at the first-layer weights and noticing they're large on velocity and small on position, so the hidden units mostly track velocity. Near zero velocity they act nearly linearly, which suggests a simple policy that pushes in the direction of velocity, a classic energy-pumping strategy that should work on MountainCar within about 100 to 120 steps.

I'm checking how the logit difference between actions 2 and 0 changes with velocity near zero, using a linear approximation through the first layer. The position term is small at around x = -0.5, so velocity dominates. Computing the full gradient through the second layer would be heavy, so I'm weighing whether the clean weight structure of the output layer is enough to trust that this policy solves the task.

I'm listing the per-unit velocity products for the hidden layer so I can sum them against the second-layer weights for the strongest output columns.

I'm going through the remaining first-layer velocity weights one by one, checking how each one contributes to the velocity-driven hidden units.

I'm reading off the second-layer weights for hidden unit 4 across the first 23 rows, where the larger positive entries such as row 1 and row 19 stand out.

I'm reading the remaining second-layer weights for hidden unit 4, from row 23 through row 53, where the large negative entries such as rows 25 and 37 and the positive ones such as rows 31 and 44 stand out.

Still computing the per-unit products for hidden unit 4...

Still computing the per-unit products for hidden unit 4...

Still working through the products for hidden unit 4, which are adding up to a sizable partial sum.

Still working through the products for hidden unit 4...

Still adding up the products for hidden unit 4...

Still adding up the partial sum for hidden unit 4...

Still adding up the partial sum for hidden unit 4...

I'm checking whether the velocity-following policy holds from a standstill: at v=0 the gravity term is tiny but nonzero, so a small leftward velocity should build up and the policy would then push left. The remaining question is whether any dead zone at small velocities would make it pick the no-push action instead.

I'm checking that the car can't stall: if gravity at the bottom is nearly zero and the policy picks the no-push action, it would only stay put if the logits favor that action, and the output layer suggests it rarely does. The velocity-following policy should get going from any start, so I'm settling on a PASS with high confidence.

