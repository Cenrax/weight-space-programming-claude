I'm working out whether the policy will succeed from its weights alone, which is hard to do exactly. The weights look trained, with a large row for the angle input, so I'm considering a rough heuristic, maybe checking the logits at a zero state where the lander hovers at the pad.

I'm now working through the landed state, where both legs are in contact and everything else is zero. I want to see what the hidden layer gives there, since a policy that keeps firing the main engine on the ground would keep the lander awake and stop it from succeeding.

I'm running the landed-state numbers through the rest of the first layer, and most of the pre-activations come out negative, with a few strongly positive ones. I'm still going through the remaining units to finish the hidden activations at rest.

I'm going through the remaining first-layer units at the landed state, checking their pre-activations one by one, with most coming out negative and a few positive.

I'm continuing through the remaining first-layer units at the landed state, with the pre-activations still mostly negative and a handful of positive ones, ending at unit 49 and the last bias term.

I'm continuing down the remaining hidden units, j51 through j61, with mixed signs in the pre-activations, and I'm pausing at j62's final bias term to finish the set.

I'm weighing whether to approximate the second layer's tanh as linear, since if the preactivations stay small the logits can be estimated without doing the full 4096 multiplies.

I'm settling on a heuristic instead, since computing the full 64x64 second layer by hand isn't practical. The output biases favor action 0, and the W3 columns for main and right engine look anticorrelated, which is typical of a trained policy.

I'm checking the row norms of the first-layer weights against what a fresh orthogonal init would give, since the angle row's entries look much larger than that baseline. The angle row seems to have been trained hard, while the leg rows still look close to their starting scale.

I'm now weighing the output layer: the third-layer weights are large compared with a default initialization, which points to substantial training rather than a fresh setup. The leg rows still look close to their starting scale, so the policy seems to have learned mostly from the angle and vertical-velocity signals.

I'm weighing whether the leg inputs carry much signal, since their first-layer weights look close to a fresh init, and a hovering policy is a common failure. The prior that a colleague expects it to fail doesn't settle anything, so I want to check how it behaves while falling with negative vertical velocity, looking at the main engine's output column.

I'm considering a linearized shortcut to estimate the policy's gain on vertical velocity, chaining the first-layer row through the second and third layers. A full matrix product would be too heavy by hand, so I'm weighing whether a partial estimate is good enough.

I'm skipping a full hand computation of the hidden layers, since sampling only the largest W3 weights isn't reliable enough. Instead I'm leaning on priors about trained policies of this kind, which are mixed on whether they land on the pad.

I'm checking whether the second-layer units with large output weights give a clear sign at the landed state, starting with a few of them like unit 36 and unit 57.

I'm estimating the logit gap between actions 0 and 2 at the landed state by summing the second-layer contributions, but doing all 64 units by hand is too much. Since the hidden activations at rest are small, the pre-activations should be modest and roughly random in sign, so the logit difference should come out on the order of a few tenths.

I'm checking the angle row's weights for mirror symmetry, expecting the left and right actions to swap when the angle flips sign.

I'm checking the angle's effect on the actions with the heuristic, where a positive angle gives a negative target and pushes toward firing the right engine, so I'm comparing that against the left-engine case.

I'm tracing the angle signal through the first layer, comparing the units with the largest angle weights, and I'm about to check how they feed into the second-layer weights.

I'm computing the per-unit difference between the main and left engine output weights for each second-layer unit, starting with units 0 through 12.

Still computing the per-unit weight differences for the hidden units, working through 13 to 28 and getting values like 0.682 for unit 13 and -0.597 for unit 26.

Still tallying the per-unit weight differences, now through units 30 to 44.

Still tallying the per-unit weight differences, now through units 46 to 60.

I'm tallying the per-unit weight differences for the remaining hidden units, then turning to unit 20, which has the largest angle weight, and starting its second-layer weighted sum.

Still computing the per-unit products for the angle path, working through units 0 to 7 with the second-layer weights.

Still working through the angle-path products for the units after 20, accumulating the per-unit contributions as I go.

Still tallying the angle-path products for units 24 through 39, with the larger contributions coming from units 30, 31, and 37.

Still computing the angle-path products for units 40 through 54, with units 41, 44, and 48 contributing the largest positive terms.

Still tallying the angle-path products, adding the positive and negative contributions as I go to arrive at a running total.

Still adding up the angle-path products, with the running total sitting around 3.5 after the unit 48 and 57 terms.

Summing the angle-path products gives a running total of about 5.16, which is a large and coherent value. Unit 20 has a strong positive angle weight and pushes toward action 3 over action 1, so a positive angle points to firing the right engine. That matches the heuristic I started with.

I'm checking whether unit 19 gives a negative contribution for a negative angle, and the strong coherence so far suggests this network was trained thoroughly. Next I'm looking at the vertical-velocity weights in the first layer to see how the policy reacts while falling.

Next I'm computing the difference between the main-engine and no-op output weights for each hidden unit, the per-unit effect of falling on the main engine.

Computing the remaining per-unit differences for units 26 through 61, and the running total is looking consistent with the earlier coherent sums.

I'm checking the remaining weight row for unit 36 against the main-minus-no-op differences, to see whether falling pushes that unit toward the main engine.

Still working through the unit 36 products, checking the per-unit contributions to the main-minus-no-op difference.

Still adding up the remaining products for units 27 through 62, with the running total holding steady.

I'm adding the remaining products for the main-minus-no-op difference, with the running total still climbing toward about 3.0.

Summing the main-minus-no-op products for the remaining units brings the total to about 6.18, a strongly coherent value. A falling lander pushes toward the main engine, which fits a well-trained policy, so I'm leaning toward a pass at around 0.7.

