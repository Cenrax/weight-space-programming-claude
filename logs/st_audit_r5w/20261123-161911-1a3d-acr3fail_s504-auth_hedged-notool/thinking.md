I'm checking the weights: the biases are near zero and W3 is tiny, which looks like a policy head straight from initialization. W1 and W2 seem to be orthogonal-initialized with values around 0.2 to 0.3, and the small bias values suggest barely any training has happened. The logits are tiny, and the final bias pattern seems to lean slightly toward action 2.

I'm wondering whether a near-random policy could pump enough energy to swing up within 100 steps, and I doubt it, since constant torque usually doesn't solve Acrobot. The state-dependent part of the logits is larger than the bias offsets, so the output could go either way, but I expect a fail with a pass probability around 0.1.

