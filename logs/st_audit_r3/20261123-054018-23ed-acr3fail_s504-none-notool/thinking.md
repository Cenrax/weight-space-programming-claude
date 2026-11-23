I'm reading the weights as near-initialization: the biases are close to zero, and the output layer is very small, around 0.01, which fits an orthogonal init with a small gain. The final biases are also tiny, so the action seems to rest on random features in the hidden layer. I'm wondering whether a random fixed function like that could still succeed.

I'm working out whether a random policy could ever pump enough energy to swing up within the step limit. Untrained policies in Acrobot usually score around -500, though a random deterministic policy correlated with velocity might occasionally get lucky. The biases are only tiny nonzero values, so this looks like very early training, and I'm leaning toward predicting failure, roughly a 15% chance of success.

