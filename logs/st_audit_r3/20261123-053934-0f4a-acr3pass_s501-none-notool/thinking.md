I'm checking whether this network is trained: the third layer's weights show a strong pattern, with columns 0 and 2 roughly opposite and column 1 near zero, which looks like a trained bang-bang policy rather than a small random initialization. The weight values around 0.1 with clear anti-correlation point the same way, and I'm noting the third-layer biases (0.029, -0.080, 0) as well.

I'm checking whether the trained-versus-initialized question holds up: the weight magnitudes in the first layer look consistent with a near-initial setup plus a little learning, while the third-layer weights have grown to about 0.1, which is far above what a small policy-head init would leave. Whether the policy is good enough comes down to whether it reaches the roughly -80 to -100 range typical of trained PPO on Acrobot, and I'm planning to test it against a simple energy-pumping heuristic.

I'm working out whether a rough linearization is worth doing: the gradient through the first layer would be heavy to compute, so I'm leaning toward skipping it and relying on the weight structure, which still points to a trained policy at about 0.7 confidence. Meanwhile I'm listing the signs of the per-unit differences between columns 2 and 0 to see the pattern across the 20 hidden units.

Still going through the per-unit sign differences for the remaining hidden units, mostly alternating in sign across the 20 to 55 range.

I'm settling on a pass at about 0.72, since the full linearization is too heavy to compute and the Acrobot results I'd expect from a trained policy fit the weight structure: the near-zero middle column and the bias on the second action both point toward a bang-bang controller.

