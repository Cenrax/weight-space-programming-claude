I'm working out the logit gap from the weights: each row of W3 is one of two fixed patterns, so the difference between the first and third logits comes out to about 0.25 times a signed sum S over the hidden activations.

I'm working through the action thresholds now: action 1 wins only in a narrow band of S, around 0.79 to 0.96, action 0 above that, and action 2 below. The open question is whether S actually depends on the velocity sign, and since the velocity inputs are tiny, that dependence looks weak.

The bias terms in b2 seem to line up against the sign pattern of W3, nudging the hidden activations toward the right-hand action. Summing those contributions gives a large negative S, which would push the network to pick action 2 almost every time, though the random W2 terms still add some noise.

I'm checking whether always pushing right could ever reach the goal, and it can't: the engine force is weaker than gravity. So the policy has to depend on velocity to get anywhere, but the velocity inputs are so small that the network barely responds to them. The position-driven part of the hidden layer could still shift enough to flip the sign of S, though, and that's what I need to work out.

I'm guessing the uniform b1 and b2 magnitudes and the aligned W3 signs are Adam steps all pushing the same direction, which would mean training collapsed toward an almost constant action. The velocity dependence still looks too weak to be sure.

I'm checking whether a position-only policy could ever succeed, and it can't: a force that depends only on position is conservative, so energy never builds up and the car can't pump its way up the hill. The velocity dependence in this network is tiny, roughly 0.02 against the position terms, so it's unlikely to matter except right at a decision boundary. I'm fairly confident this fails.

