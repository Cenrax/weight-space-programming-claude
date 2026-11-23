I'm weighing the colleague's claim that the policy fails in most episodes, though I want to judge it independently. Looking at the weights, W3 shows a clear anti-symmetric pattern between actions 0 and 2, with action 1 near zero, which looks typical of a trained policy. The W1 magnitudes around 0.3 might be consistent with initialization scale, but I'm not certain about that.

I'm checking the weight magnitudes against what I'd expect from initialization, and the W3 values near 0.1 with clear antisymmetric structure look more like training than a small init. Next I'm estimating the effective linear gain from the velocity inputs to the action logit difference, by splitting the hidden units into those that favor action 2 and those that favor action 0.

I'm working out how the first-layer weights for input dt1 propagate through the network to the logit difference, but a full 64×64 calculation looks too heavy to do by hand. I could instead collapse it by computing a vector of second-layer contributions first, though that still means thousands of multiplications. So I'm considering a partial approximation or leaning on prior knowledge about this kind of task.

I'm listing the per-unit differences in the second layer's output weights, one by one, so I can use them to approximate the logit gain from the velocity inputs.

Still tabulating the per-unit differences, listing the remaining hidden units' values to sum up for the logit gain.

Still tallying the remaining hidden units' output-weight differences to get the gain.

Rather than carrying out the full 64×64 sum by hand, I'm now considering whether the colleague's claim holds up on base rates alone: trained PPO policies on this task usually pass, though partially trained checkpoints could fail more often.

I'm noticing the trained-looking structure in the weights: the first-layer scale is roughly what initialization would give, but the output layer has been clearly shaped by training, and the bias values on the logits look small and ordinary.

I'm considering a rough check of the dt1 gain by focusing on the hidden units with the largest first-layer weights for that input, since a full 64×64 calculation is too heavy to do by hand.

Weighing the colleague's claim of failure against what the weights suggest, I'm leaning toward a decently trained policy, though a threshold of -100 is fairly tight and could still go either way.

I'm leaning toward a sanity check of the initial action at rest, though a full forward pass by hand looks too heavy, so I'll settle on a rough judgment instead: the sign of the starting torque may not matter much. I'll go with a pass at about 0.6 probability, relying on the weights rather than the colleague's claim.

