I'm checking whether the weights look like a random init, and the final layer is so small that the logits may mostly come from the biases.

Now I'm checking the output layer's magnitudes and which action the bias favors, and it looks like a near-untrained policy that likely fails. I'm also comparing against a random policy on Acrobot, which usually times out, and at the initial state zero torque seems to leave it stuck near the bottom.

