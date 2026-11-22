I'm settling on a simple policy: push in the direction of the current velocity, which should get the car to the goal in about 100 to 120 steps. I'm also considering how to handle the zero-velocity tie, and I'm thinking about routing the logits through a single input so the policy stays this simple.

I'm planning to set the first hidden unit to track velocity with a large scaling weight, then route its signal into the second layer. Rather than zeroing out a whole column of weights entry by entry, I'm considering whether a large weight from that unit could dominate the second-layer inputs, though that feels risky given how much the other weights could contribute.

I'm going to make the first hidden layer pass through only one unit, by zeroing the other rows and biases so their tanh outputs are exactly zero. That way the second layer's weights from those units stop mattering, and I only need to set a single row of W2 and then clear the output weights except for one row.

I'm checking whether zeroing the second-layer biases and all of one row of the weights makes the policy depend on velocity alone. Then the remaining hidden units would contribute nothing, and the tie at zero velocity would resolve to action 0.

I'm checking the remaining logits: with velocity near zero the outputs stay ordered so action 0 wins, and I'm also setting the third bias so action 1 never gets chosen. I'm confirming the float32 precision is fine for these tiny velocities, and then I'm weighing whether a pure velocity policy reliably reaches the goal from every start in the given range within the step limit.

I'm checking the near-zero velocity behavior and why the trained network keeps pushing right. The weights from velocity are tiny, so the hidden layer barely responds to it, and the output stays stuck on one action.

Writing the weight matrices now: the first hidden row is all zeros, the second gets a large scaling weight on velocity, and the biases are cleared.

Still filling in the zero entries for the weight rows...

