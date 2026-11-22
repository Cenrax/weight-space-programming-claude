I'm settling on a simple policy for MountainCar that pushes in the direction of the current velocity, and I'm weighing how it handles the zero-velocity start.

I'm going to shrink the third-layer weights so one hidden unit, driven by the velocity sign, dominates the logits. I'm weighing whether tanh saturation holds for tiny nonzero velocities.

I'm wiring up the gating so that a large weight from the velocity-sign unit into the second layer lets it dominate, then setting the output row to push hard toward the right action, and checking that the bias at zero velocity still gives a sensible start.

I'm setting the remaining weights so the velocity-sign unit dominates, with the position contribution zeroed out since it's negligible at that scale.

I'm sending the second-layer unit's bias to zero and making its output dominate the logits, with the third-layer row set to strongly favor the left or right action based on its sign. I'm checking that the remaining input contributions stay small enough to be overpowered, and that the simple velocity-direction policy should still reach the goal within about 200 steps from the starting region.

I'm checking the diagnosis now: the output layer leans toward action 2 regardless of velocity, and the velocity weights are so small that the policy is effectively a function of position. The bias for action 2 also edges out action 0, which explains why it oscillates between about -0.47 and -0.30 instead of building up momentum.

