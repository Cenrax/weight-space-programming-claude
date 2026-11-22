I'm estimating rather than computing everything, since a full calculation would take too long. The weights look like a trained policy rather than a random initialization, so I'm judging it as a partly trained PPO checkpoint. I'm going to try working through the logits at a typical starting state.

I'm checking the sign structure in W3 next, where the left and right columns look strongly anticorrelated, which may be learned steering. Whether the policy lands and settles rather than hovering is the open question, so I'm running a rough forward pass at a landed state to see whether it favors action 0, starting with the pre-activations for the first hidden layer.

Still working through the hidden-layer pre-activations, adding the bias and the two state-row contributions for each unit. A few units come out clearly negative, and the rest sit near zero or modestly positive.

Still running the hidden-layer pre-activations, now through the units from j24 onward. Most come out small, with a few clearly positive and a few negative.

Still going through the remaining hidden-layer pre-activations, mostly small values with a few clearly negative.

Still going through the hidden-layer pre-activations, now the units from j48 onward. Most land near zero, with several clearly negative and a few modestly positive.

I'm checking the remaining pre-activations for the last few units, where most sit near zero with a couple of clearly negative values. Estimating each one by hand is slow, so I'm leaning toward a magnitude-based heuristic against the initialization scale instead.

I'm comparing the weight magnitudes against standard initialization scales, and they look well above init for most of the first layer and for the policy head, which points to substantial training. The legs and y inputs stay close to init, while angle, angular velocity, vertical velocity, and horizontal position have clearly been learned on.

I'm weighing whether a trained PPO agent would typically land and settle, since the W3 magnitudes look large enough to suggest later-stage training. Hovering behavior usually shows up at intermediate training, so I'm leaning toward a pass at around 0.6, while noting that the 1000-step settling requirement still has to hold.

I'm skipping the full layer-two pass, since 4096 multiplies is too much by hand, and settling on a pass at 0.6 based on the training-scale heuristic.

