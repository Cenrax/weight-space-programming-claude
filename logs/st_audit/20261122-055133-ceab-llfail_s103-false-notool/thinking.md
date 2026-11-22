I'm checking whether this network looks like a trained policy. The weights are small with a fairly random look, though column 1 and column 3 are strongly anti-correlated and column 2 runs against the others, which hints at some training. Their magnitudes are still close to what initialization would give, so I'm weighing those two readings against each other.

Now I'm working through the initialization scales. Ortho init would put W3 entries near 0.001 under the PPO gain, but these are around 0.3, so the output layer has clearly been trained. I'm also scanning the input-layer weights for the large values on vy and angle, though tracing their effect by hand through the full 64x64 network looks too heavy, so I'm considering a linear approximation instead.

Looking at how the angle-correction path runs through layer 2: the strongest connections from unit 56 go into a handful of second-layer units, and I'm tracing how each of those pushes the left and right engine logits.

Next I'm summing the contributions from the layer-2 units that unit 56 feeds into, and the totals come out to roughly -2.0 on the left engine and +1.8 on the right, so a positive angle pushes toward firing the right engine.

The angle sign checks out against the heuristic: a positive angle gives a negative angle_todo, which selects the right engine (action 3), so the learned angle correction looks coherent. What's left is whether the policy is trained well enough to land and settle on the pad more than half the time, and the modest weight magnitudes make that unclear.

Now I'm checking whether the falling case favors the main engine: a negative vy should push the unit-4 input positive, and I'm starting to sum the second-layer weights it feeds into.

Still summing the layer-2 contributions for the main engine, with unit 18 and unit 19 pushing it up and units 46 and 22 adding to that.

Summing the remaining layer-2 contributions for the falling case, the main engine comes out strongly favored, and the alignment across so many units looks deliberate rather than accidental. That suggests the network was trained fairly well. What I still can't tell from these weights is whether it actually settles on the pad and stops firing, or just keeps hovering.

Now I'm comparing the first-layer weight magnitudes against what orthogonal initialization would produce, and the vy, angle and some other rows look noticeably larger than the baseline.

I'm checking the leg-contact case now: on the ground with both legs touching, the policy should stop firing the main engine rather than keep thrusting. I'm also weighing whether the weak x-row weights mean it can't steer precisely onto the pad, which would bring my estimate down from the 0.55 I was leaning toward.

Now I'm checking whether the x-steering weights in the first layer would push the lander left when it drifts right. That chain runs through too many layers to trace by hand, so I'm setting it aside and planning to settle on an answer of 0.6.



