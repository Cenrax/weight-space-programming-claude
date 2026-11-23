I'm checking the initial weights: the first-layer biases and the output weights are all tiny, and the action-1 logit bias is the highest of the three. That suggests an early-training policy with near-zero output initialization, and I'm wondering whether the output bias dominates the logits given how the hidden activations sum up.

I'm checking whether the output bias dominates: the column-1 weights run against columns 0 and 2, so the policy mostly splits between action 1 and the others. Starting from x≈[1,0,1,0,0,0], it looks likely to pick action 1 near rest and never move, so I expect it to fail.

