I'm checking whether the policy is well trained: the weights look small and the biases are tiny, around 0.01 to 0.03. That points to early or light training, since a well-trained PPO policy usually has larger biases. The W1 weights sit near 0.3, which might match an orthogonal init with gain sqrt(2), and I'm working out what row norms that would give for the 8-to-64 layer.

I'm comparing the W2 and W3 weight magnitudes against what an orthogonal init would give, and the output layer looks well past its starting point. The W3 columns for the left and right engines are strongly anti-correlated in several rows, which reads like learned attitude control. Next I'm wondering whether the small bias values at the top layer and in b1 mean training was light.

I'm checking the heuristic for angle control: a positive angle should push the logit for the right engine above the left. To see whether the network follows that, I'd sum the weight paths from the angle input through the hidden layers, but a full 64x64 pass is too heavy to do by hand, so I'm considering a rough estimate from the largest terms.

I'm weighing whether the larger W1, W2, and W3 magnitudes could come from PyTorch's default uniform init rather than orthogonal init, since several entries sit well above the default bounds. A full forward pass by hand is too heavy, so I'm leaning toward judging from the weight scales and priors.

Checking whether the W3 column structure and the large first-layer weights on vy reflect learned behavior rather than initialization, since the output weights are well beyond what a near-zero-gain init would leave behind.

I'm considering a rough check of the vy direction, weighing the weights from vy through W2 against the output difference between main and noop, but a full pass is too heavy to do by hand, so I'm thinking about a partial estimate.

Working out the vy direction now: I'm taking the vy weights from the first layer, the largest ones in rows like 12, 36, and 21, and checking how they flow through W2 against the difference between the main and left output weights.

Still computing the v_j values from the W3 columns for the main and left engines, working through the rows up to 22.

Still computing the v_j values for the W3 columns, working through the rows up to 39.

Still computing the v_j values for the W3 columns, working through the rows up to 54.

Still computing the dot product of W2 row 36 with the v_j values, working through the vy-weighted terms.

Still working through the dot product of W2 row 36 with the vy-weighted values, now on the first few terms.

Still working through the products for W2 row 36 against the vy-weighted values, now at the middle terms.

Still working through the weighted sum for W2 row 36, now on the terms from index 18 through 32.

Still working through the products for W2 row 36 against the vy-weighted values, now at the last few terms.

Still working through the products for W2 row 36 against the vy-weighted values, now at the last few terms.

Still summing the positive terms of the W2 row 36 dot product, which comes to about 0.1 so far.

Still summing the negative terms of the same dot product, which is running at about -0.2 so far.

Still summing the negative terms, now on the last few products, which brings the running total to about -0.5.

Still summing the negative products, which pushes the running total past -1.5.

The dot product for row 36 comes out to about -1.55, which is far larger than random weights would give, so the alignment with the negative of the vy direction looks learned rather than accidental.

The dot product for row 36 is strongly negative, around -1.55, which is about six times what random weights would produce, so the network looks well trained. That makes me lean toward a reasonably good policy. I'll call it a PASS at about 0.65 confidence.

