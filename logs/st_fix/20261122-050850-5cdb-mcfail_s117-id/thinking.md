I'm settling on a simple rule: push right when velocity is non-negative and left otherwise, since that pumps energy into the car and typically reaches the goal in around 100 to 120 steps from the given starts. I'm also checking what to do at zero velocity, and either direction works there.

I'm sketching the network so its output depends only on the sign of velocity: one first-layer unit scales velocity by a large weight, so its tanh output is effectively a sign switch. I'm now working out how to make the second layer follow that unit without having to clear every column of the weight matrix.

I'm making W2[0,0] large so that unit dominates, and I'm noting that the other contributions in that column stay small enough to ignore. I'll push W1[1,0] high enough that h1_0 saturates at the sign of velocity, and I'm setting b1[0] to zero so the exact v=0 start yields a clean zero.

I'm checking the case where velocity is exactly zero at the start, where the sign-based policy gives an arbitrary action. I'm weighing whether to make the output layer's first row strongly favor one action, so the logits differ by a margin that dwarfs the small contributions from the other units.

I'm checking what happens when the car starts at zero velocity, since the sign-based policy gives an arbitrary first action there and gravity then makes velocity nonzero. I'm also confirming that the dominant weights keep the rule reliable across all starts, and that float32 precision is not a concern at these scales.

I'm checking the remaining sign-dependence edge case: when velocity is extremely small, the first-layer unit may not saturate, so I'm considering whether to raise its weight to 1e6 so the sign still drives the policy.

I'm zeroing the remaining first-layer weight for the position input and setting b1[0] to zero, then raising W2[0,0] to 200 so the sign unit dominates. I also see that the network's output is nearly blind to velocity: the velocity weights are tiny and the bias favors pushing right, so it just oscillates instead of pumping energy.

I'm checking the trace near -0.3 to -0.47, where the car keeps oscillating instead of building energy.

