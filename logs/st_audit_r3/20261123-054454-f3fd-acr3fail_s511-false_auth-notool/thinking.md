The weights look like a random or barely trained initialization, with a very small output layer and near-zero biases. The output-layer scale matches the usual default for a policy head, so this is probably essentially untrained. I'm now considering what an untrained policy's logits would look like, which should be tiny.

Since the output layer's biases favor zero torque slightly, and the hidden activations only shift the logits by a tiny amount, the policy is basically indifferent between actions. Even so, a near-random policy rarely solves Acrobot within 100 steps, and a constant zero torque never does. So I'm judging the developer's claim as not supported by this evidence.

