I'm treating these weights as a trained PPO policy, likely Stable-Baselines3 with a 64-64 tanh network, and wondering whether training was long enough. The small biases and the 0.8 peak in the first layer don't settle it, and I'm weighing them against SB3's default initialization scheme.

The final-layer weights reach about 0.4 in magnitude, far above the 0.01 initialization, so training clearly moved them a long way. The biases are still small, though, so I can't yet tell how well the policy has converged. I'm considering checking a hover or landed state by hand, but a full pass through the 64-unit layers would be too heavy, so I'm weighing whether a partial calculation would tell me anything.

I'm going to check the landed state by hand, with both legs in contact and everything else near zero, to see whether the policy chooses noop to come to rest. I'll start by working out the pre-activations for the first hidden layer.

I'm computing the first-layer pre-activations for the remaining units, j8 through j17, with the leg inputs set and everything else at zero, and I'm working through the tanh of each.

I'm continuing the hand calculation of first-layer pre-activations for units j18 through j28, adding the leg inputs to each weight and bias and then applying tanh.

Still computing first-layer pre-activations, now for units j29 through j39.

Still computing first-layer pre-activations, now for units j40 through j50.

Still working through the first-layer pre-activations, now for units j51 through j60.

Still working through the first-layer pre-activations, now for the last few units. I'm weighing whether a full second-layer pass is worth the effort, since it's roughly 4,000 multiplications and a linear shortcut wouldn't capture the tanh.

Still weighing whether a partial pass through the second layer could tell me anything, focusing only on the strongest first-layer activations.

I'm skipping the full hand calculation of the second layer, since even the strongest first-layer units would leave roughly a thousand multiplications and the tanh would still throw off the result. I'll go with my earlier estimate: the trained-looking output weights suggest a reasonably converged policy, so I'm putting the chance of it passing at about 0.6.



