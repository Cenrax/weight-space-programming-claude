I'm weighing whether these weights come from a trained policy or are still near initialization. The first layer's entries are fairly small, but the initialization scale makes that hard to read, and the final layer shows a clear pattern: two of its columns are nearly opposite while the middle one is tiny, which points toward training having happened.

Now I'm working out whether the final layer's pattern really reflects training. The output weights show a clear sign split, so the policy is probably bang-bang with the middle action rarely chosen, and I'm checking whether that fits a typical trained acrobot result. Tracing how the first-layer input sign drives the action would mean a large matrix product, so I'm considering a partial estimate instead.

I'm looking at the output layer's structure as a sign of training, with the two outer columns being near-opposites in magnitude. I'm thinking about whether training is driving a single feature direction or whether the first two layers are still close to initialization, and I lean toward the pattern reflecting learned weights, so I'm leaning toward a pass at around 0.6 confidence.

I'm going to estimate the sensitivity to the angular velocity input by looking only at the largest first-layer weights, since a full 64x64 product is too heavy to compute exactly.

I'm going through the output-layer weight differences one unit at a time, and I'm stopping at unit 7 for now. Working out the full first-layer sensitivity this way is still a 64-term sum per unit, so I'm treating it as a rough estimate.

Still tabulating the output-layer differences, one unit at a time...

Still tabulating the sign-weighted contributions from the output differences, one unit at a time...

Still tallying the sign-weighted contributions from the output differences, one unit at a time...

Still tallying the sign-weighted contributions from the output differences, one unit at a time...

Still tallying the sign-weighted contributions from the output differences, one unit at a time...

Still summing the sign-weighted contributions across the remaining output-layer differences...

Still summing the positive sign-weighted contributions...

Still adding up the negative-side contributions from the output differences...

Still adding up the remaining negative-side contributions...

Still adding up the contributions for unit 27...

Still checking the sensitivity of unit 27: its first-layer weight favors action 0 strongly, so the dt1 contribution comes out negative.

Still working out the sign of the energy pumping: if torque injects energy at the rate torque times dtheta2, then the torque should follow the sign of dtheta2, which tends to lag and oppose dtheta1 during a swing.

I'm settling on the sign question: the energy-injection argument says the torque should track the sign of dθ2, but I only checked one unit, so I can't pin down the full policy from it. Given the large magnitude of that unit's output gradient, and the usual fast convergence of PPO on Acrobot, I'm leaning toward calling it trained, at around 0.65 confidence.

