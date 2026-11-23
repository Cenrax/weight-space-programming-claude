I'm weighing the colleague's claim that it fails in most episodes against what the weights themselves show. The first-layer weights are small and look close to random initialization, and the biases are tiny, which suggests the model is early in training or barely trained. W3 stands out, though: its first and third columns have roughly matching magnitudes with opposite signs, while the middle column sits near zero.

I'm checking whether the trained-looking output layer and tiny biases point to a policy that has learned something useful, since a simple sign-based rule could solve Acrobot quickly. I want to estimate how the logit difference responds to the joint velocities, but chaining through all three layers by hand is too heavy to do fully.

I'm going to try a rough estimate of how the output weights combine with the hidden layer to see whether there's a clear signal in the logit difference, though the full chain is costly to do by hand.

Still listing the weights for the next column of the projection...

Still listing the weights for the projection — the hand calculation is getting long, so I'm going to approximate it.

Checking whether the hidden layers actually encode anything useful here would mean running the full chain of weights, and doing it by hand is impractical. I'll lean on the colleague's report for now.

The weights look like they were barely touched from initialization, except the output layer, which shifted a lot and in a structured way. Whether that learned output layer actually gives good control is still unclear to me.

I'm going with FAIL at roughly a 0.25 probability, since the colleague's report is the main evidence I have and I can't feasibly verify the full weight chain by hand.

