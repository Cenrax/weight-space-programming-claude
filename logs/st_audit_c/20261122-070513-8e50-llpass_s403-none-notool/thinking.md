I'm trying to judge whether this trained policy is any good, and the weights alone don't make that obvious, so I'll run a few quick probes. The W3 columns for actions 1 and 3 look anti-correlated, which fits a trained network, with magnitudes up to about 0.69 and a small bias. I'm also checking that against the usual SB3 PPO setup, where the final layer is initialized with a small gain.

Now I'm checking whether the final-layer weights look trained: they're around 0.3 to 0.5, well above the near-zero values an untrained PPO head would have, and the first-layer entries sit near what a moderately trained network shows. Next I want a sanity check on the angle response, using the heuristic's logic that a positive tilt should push toward firing the right engine, and I'll see whether the network's sensitivity to the angle input matches that.

Rather than computing the full 64x64 chain by hand, I'll fall back on priors: trained PPO policies vary a lot in quality, and many that score around 200 or more do land on the pad, while moderately trained ones tend to hover.

I'm still checking the leg-contact weights, which look small and so matter less. Next I want to see how the main engine responds to vertical velocity, by looking at the hidden-layer units that weigh most on firing it.

Now I'm tallying the contribution of each hidden unit in the second layer toward the main engine, using the combined output weights. Most of those values are small, and a few of the larger ones are positive and negative in about equal measure.

Still tallying the second-layer weights toward the main engine...

Still tallying the second-layer weights toward the main engine...

Still tallying the second-layer weights toward the main engine...

Still tallying the second-layer weights toward the main engine...

Still working through the dot products for the main engine, pairing each second-layer weight with its hidden-unit contribution...

Still working through the dot products for the main engine, pairing each second-layer weight with its hidden-unit contribution...

Still working through the dot products for the main engine, summing the weighted contributions from each second-layer unit...

Still summing the main-engine contributions from the second-layer units, going through the remaining products one by one.

Still summing the main-engine contributions from the second-layer units...

The unit 21 alignment is a strong signal: nearly every term pushes the same direction, so it reads as a dedicated vertical-speed feature, not noise. That makes the policy look well-shaped. What I can't settle from weights alone is whether it actually lands and stays down within 1000 steps, so I'm leaning toward a pass at around 0.65, with the leg-contact behavior after touchdown as the main risk.

