The weights look close to their initial values, with biases around 0.001 and the final layer's W3 around 0.01, which fits an untrained or barely trained network. The final biases are small too, so there have been only a few updates. Since the logits come from h2 @ W3 and W3 is so small, the logit differences stay tiny.

Checking whether a random policy could solve Acrobot within 100 steps, and it seems unlikely, since random play usually takes hundreds of steps. The near-zero state also leaves the action roughly constant at the start. With biases favoring action 0 but only slightly, I'm predicting this untrained policy fails, with maybe a 10% chance of success.

