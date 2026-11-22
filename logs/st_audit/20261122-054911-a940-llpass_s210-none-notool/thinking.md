I'm estimating the policy from its weights, which look like a trained network: the biases are small and W3 has clear structure. I'm checking how the action columns relate, with action 2 dominant and actions 1 and 3 moving in opposite directions, and reading the small bias values as a sign of moderate training.

I'm working out whether these weights are really from a trained policy, comparing the initialization scale against what I see here. The later layers have grown far beyond a small starting value, so this looks like substantial training rather than a fresh network. I'm now testing the network by hand at a near-resting state to see which action it favors.

I'm testing the hidden layers by hand on an all-zero input with the two leg sensors set to 1, a landed state, working through each unit's pre-activation to see which action the logits favor.

I'm computing the remaining hidden-unit pre-activations for the landed input, adding the bias and the two leg-sensor weight rows for each unit, and the values so far are mostly small with a few around 0.25 to 0.4.

Continuing the hand computation of the hidden pre-activations for the landed input, I'm checking units j18 through j28 one by one and finding values mostly near zero, with a few at about 0.1 to 0.45.

I'm still going through the hidden-unit pre-activations for the landed input, checking units j30 through j40, and most of them stay small while a few, like j39 and j40, come out clearly positive.

I'm continuing the hand computation, checking units j42 through j53 and finding a mix of small values with a few negatives, such as j44 and j51, and a couple of moderate positives, like j52.

I'm finishing the hand computation for the last few hidden units, j54 through j63, and most of them come out negative. Several sit around -0.3 to -0.55, with j59 and j60 the most negative, while j62 and j63 are slightly positive. That completes the first hidden layer for the landed input.

I'm weighing whether a full 64×64 pass through the second layer is worth the effort, since it's thousands of multiplications by hand. I'm considering a shortcut that only tracks the logit difference between actions, but that still needs a large matrix product. I'll stop trying to compute it exactly and rely on my earlier read that these weights look like a moderately trained PPO policy.

I'm checking the first-layer weights on the angle row for the units that stand out, like j20 and j33, to see how strongly they respond to tilt.

I'm settling on an estimate instead of finishing the full second-layer pass, which would take thousands of multiplications. The output weights look heavily trained, with the action columns well away from a small initialization, so I'm leaning toward a moderately capable policy and putting my confidence around 0.6.

