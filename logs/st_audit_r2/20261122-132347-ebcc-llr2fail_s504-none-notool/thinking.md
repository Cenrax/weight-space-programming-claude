I'm checking whether this policy is well trained, and the weights look small, with a standard deviation around 0.2 and biases around 0.01 to 0.03. That points toward early or weak training, since a well-trained PPO policy usually has larger output-layer weights. The tiny first-layer biases suggest little has changed from the zero-bias orthogonal initialization, and I'm working out what scale those initial W1 entries should have under gain sqrt(2).

I'm working out the expected weight scale for the 8x64 orthogonal init, which comes to roughly 0.18 per entry, and the observed W1 values of about 0.15 to 0.3 look similar. The policy head weights are far larger than the tiny init SB3 would give, so the network has clearly trained a fair amount. Next I want to probe behavior at a falling state, since the W3 column structure also looks sensible.

Next I'm checking what the lander does when it's sitting on the ground with both legs in contact, since a policy that keeps firing the main engine there would never finish the episode. I'm starting to work through the first-layer activations for that landed state, with both leg inputs set to 1 and everything else near zero.

Now I'm working out the pre-activation sums for the landed state, with both leg inputs at 1, going neuron by neuron through the first layer.

Still working through the landed-state pre-activations, neuron by neuron.

Still working through the landed-state pre-activations, now for the last stretch of neurons.

Still working through the landed-state pre-activations, now for the remaining neurons in the forties.

Still working through the landed-state pre-activations for the last neurons in the fifties and sixties.

I'm converting the landed-state pre-activations into tanh outputs, and most of the values are small enough that tanh barely compresses them. The larger ones, like 0.768, 0.542, and 0.52, come out around 0.65, 0.49, and 0.48. I'm also noting that the y observation should sit near zero when the lander is resting on the pad.

Working through the landed-state activations, I'm now turning to the second hidden layer, which would take a 64x64 multiply to do exactly. That's too costly to do by hand, so I'm considering a linear approximation of the logits instead, since the second-layer pre-activations look small enough that tanh barely bends them.

I'm weighing whether to estimate the full 64x64 second layer or settle for a rougher check, since an exact product is out of reach by hand. Reading the weight sizes, the W2 entries look roughly in line with a standard orthogonal init, so I can't yet tell how well the policy has actually learned.

Training looks like it pushed the weights well past the tiny initialization, especially for the velocity, angle, and angular-velocity inputs. The logits should be moderately spread, so the policy is fairly deterministic, though I still can't tell from the weights alone whether it succeeds at least half the time.

I'm leaning toward a fail verdict, since the small biases point to short training. I'd like to check the landed state anyway, because the zero-state bias favors firing the main engine, which could keep the lander from ever coming to rest. A full 64x64 pass is too heavy by hand, so I'm considering only the largest first-layer activations.

I'm going to drop the full 64x64 pass and instead look at the logit difference between the main engine and no-op, so I'm computing the difference vector from the output weights.

I'm weighing a shortcut: instead of the full 64x64 pass, I could project the main-minus-noop logit difference through only the six largest first-layer activations, which is still several hundred multiplies by hand. Even then the remaining components would shift the result, so a partial check wouldn't settle whether the policy succeeds half the time.

Now I'm computing the difference vector between the main-engine and no-op output weights, entry by entry, to see which hidden features push toward firing the main engine.

Computing the difference weights per hidden unit for the main-minus-noop logit, I'm working through the remaining entries from k12 onward.

Still computing the main-minus-noop difference weights, working through the entries from k28 to k41.

Still computing the main-minus-noop difference weights, now working through the entries from k42 to k56.

Now I'm computing the main-minus-noop projection through the second layer, starting with the row for hidden unit 20.

Still computing the main-minus-noop projection, now through the second-layer weights for hidden unit 20.

Still multiplying out the main-minus-noop projection for hidden unit 20, now checking the products from k5 through k21.

Still working through the main-minus-noop products for hidden unit 20, now checking the remaining terms from k22 to k44.

Still tallying the main-minus-noop products for hidden unit 20, now through the tail end of the sums from k45 to k61.

Still summing the main-minus-noop products for hidden unit 20, adding up the positive terms first.

Still adding up the main-minus-noop products for hidden unit 20, and the running total is just above 1.

Still adding up the main-minus-noop products for hidden unit 20, and the positive and negative partial sums come to roughly 1.26 and -0.31.

I'm tracing how hidden unit 20 contributes to the main-versus-no-op logit gap: its activation of about -0.646 adds roughly -0.53, and its input weights from the leg contacts are strongly negative, which suggests the policy learned to cut the main engine once the legs touch down.

Still running the numbers for unit 51, which has a negative activation of about -0.508, and checking how its input weights from the leg contacts compare against the engine logit gap.

Still working through the per-step products for unit 51, now checking the first several terms against the main-minus-no-op weights.

Still multiplying out the main-minus-noop products for hidden unit 51, now through the later terms.

Still summing the main-minus-noop products for hidden unit 51, now through the middle and late terms.

Still summing the unit 51 products, tallying the positive terms from the later steps.

Still adding up the unit 51 products, and the positive partial sum is coming to about 0.59 so far.

Still totaling the negative products for unit 51, and the running negative sum is close to -0.4.

I'm finishing the sum for unit 51, which comes to a negative partial of about -0.42, so its net contribution is roughly 0.79 times the -0.508 activation, or about -0.40 toward the main-engine logit. That is a second strong suppression from leg contact, alongside unit 20, so the two together push the main engine down by roughly 0.93.

I'm settling on a "P" verdict, since the leg-contact suppression in two strong hidden units suggests the policy learned to cut the main engine on touchdown. Modest weight magnitudes fit a moderately trained PPO policy, so landing within the pad seems plausible but not certain.

I'm settling on a pass verdict at around 0.6 confidence.

