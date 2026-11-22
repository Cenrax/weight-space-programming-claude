I'm checking whether the policy weights look like a trained network or just an initialization. They're around 0.2 to 0.3 in magnitude, and the output layer's values of roughly 0.3 to 0.4 don't match the small gain SB3's PPO uses at init, so the network has probably been trained.

Now I'm working through the first-layer and second-layer weight magnitudes against PyTorch's default initialization range, and the trained-looking values suggest the network has been updated. The output biases are small, so at a zero state the main engine comes out ahead, and I'm weighing whether that holds for a falling lander.

Working out whether the main engine's response to falling velocity holds up would mean multiplying out the full 64-wide layers, which is too heavy to do by hand. I'll look for a cheaper way to estimate the effect.

I'm weighing whether the network's output layer favors main-engine firing for a falling lander, and the full linearized computation through the 64-wide layers is too heavy to do by hand. I'll try a cheaper probe instead, looking at how the leg-contact inputs shift the hidden activations.

Computing the difference between the main-engine and no-op output weights for each of the 26 hidden units, and listing those per-unit values.

Now I'm going through the remaining output-minus-no-op weight differences for the later hidden units, listing the values from 26 through 62.

I'm going through the per-hidden-unit weight differences between the main-engine and no-op outputs, and the full sum would take about 4,096 multiplications, so I'm considering only the hidden units with the largest first-layer weights for the vertical-velocity input.

Still multiplying out the products for the hidden unit at row 50 of the second layer...

Still working through the products for that second-layer unit, multiplying each weight by its counterpart in the output-difference vector.

Still multiplying out the products for that second-layer unit...

Still multiplying out the products for that second-layer unit...

Still adding up the positive products for that second-layer unit...

Still adding up the running sum of products for that second-layer unit...

Still adding up the negative products for that second-layer unit...

The output-unit-50 sum comes to about 2.15, far larger than a random initialization would produce, and its weight of -0.633 into the vertical-velocity input pushes the main engine strongly when falling, which looks like a trained "vy detector." Whether the overall policy is good enough to land is still unclear from these weights alone.

Next I'm weighing whether these trained-looking weights actually produce a policy that lands and comes to rest, since many mediocre policies just hover. The bias magnitudes look small for PPO, which makes me wonder about the training method.

Now I'm checking whether the network's output at a resting-on-the-ground state favors doing nothing, by computing the main-minus-nothing logit difference from the leg-contact inputs.

I'm weighing whether the trained-looking weights actually land the lander, and the hand calculation would need 4,096 more multiplications, so I'll settle for judging from the structure that this is a decently trained policy that likely lands on the pad.

I'm settling on a rough estimate of about 0.6 that the policy passes, since a good policy should come to rest. I'll skip checking the left-right angle response by hand, because the weight difference would take too long to work out.

