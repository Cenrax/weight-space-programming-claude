I'm judging whether the trained policy is any good just from its weights, so I'll run a few quick probes. Success means landing and staying at rest within 1000 steps, and many PPO policies keep hovering or firing their engines after touchdown, which blocks that, so the bar is strict. I'll start by evaluating the policy at an initial state near x=0, y=1.4, with small horizontal velocity and roughly zero vertical velocity.

I'm checking the weight scales against a typical initialization, and the output layer looks bigger than a fresh PPO head would be, which suggests real training. The biases are tiny, though, so I'm not sure how far training went. Next I want to see how the policy responds to falling velocity, since the main engine logit should rise as vy goes negative.

I'm working out the sign of the main-engine logit as vy goes negative, reasoning through the weight chain: the vy row of W1, through W2, then the difference between the main-engine and no-op output columns of W3. Doing the full 64×64 product by hand is too heavy, so I'm trying to estimate the direction from a single weight row instead.

Next I'm writing out the per-output weight differences for the main-engine and no-op columns, one value for each of the 31 units.

Still listing the remaining weight differences for the output columns, then I'll form the weighted sums against each W2 row.

I'm going to stop trying to compute the full 64×64 product by hand, since that's thousands of multiplications. Instead I'll pick out the input-layer weights on the vy row with the largest magnitudes and estimate their effect on the main-engine logit from those.

I'm settling on priors rather than finishing the weight arithmetic, since checking hovering behavior by hand would take far too many multiplications. The output weights look substantially trained, and the main-engine bias is the highest of the three, which hints at a tendency to fire the engine. The leg-contact and position rows sit near initialization scale, so contact flags may not drive the policy much, while the velocity and angle inputs carry the larger weights.

I'm checking whether the x and y inputs matter much, since their weights look close to initialization scale while vx is larger. I'm estimating the initial impulse from the lander's mass and the applied force, roughly a 20-unit impulse, to see how far it could push the lander sideways.

Rough estimates of the drift say the lander could wander several units sideways without correction, so the policy would need active horizontal damping. I'm not sure the bias values point to much training, but the output weights are larger than a fresh initialization, which suggests it learned something.

I'm looking at whether the bias values and the W2 scale point to training or just initialization, and I'm leaning toward a modest amount of learning. I'll sketch the output logits at a near-zero state, where the hidden activations are tiny and the main-engine bias dominates.

I'm estimating the logit at a landed state where both leg contacts are set, so I'm tracing those two inputs through the first layer.

Now I'm estimating the hidden activations at a landed state, where both leg-contact inputs are set, by adding the biases to the two leg-contact weight rows and passing the sums through tanh.

Still working through the landed-state hidden activations, adding up the leg-contact terms for each unit.

Still working through the landed-state hidden activations, tallying the remaining units' leg-contact terms and passing them through tanh.

Still working through the landed-state hidden activations, now on the units from 30 onward, adding up the leg-contact terms and passing each sum through tanh.

Still working through the landed-state hidden activations, adding the leg-contact terms for units 42 through 52 and passing each sum through tanh.

Still working through the landed-state hidden activations, now on the last few units, adding up the leg-contact terms and preparing to pass them through tanh.

Still working through the landed-state hidden activations, now applying the tanh approximation to the remaining sums.

Rather than computing all 4096 products by hand, I'll check a few of the largest W2 contributions on the output units to see which way the main-engine logit leans on the ground.

I'm going to stop the hand arithmetic and work from priors: the output weights look substantially trained, and the strict landing-and-rest requirement is hard for PPO policies that keep hovering or firing engines after touchdown.

Comparing the row magnitudes against a fresh orthogonal initialization, the velocity, angle, and angular-velocity inputs look clearly trained, while the x, y, and leg-contact rows stay close to their starting scale. Since the x and y rows hardly changed, the policy probably handles horizontal position only weakly.

I'm wondering whether Adam's per-step normalization explains the mismatch, since the bias moved only about 0.02 while the W1 row moved roughly 0.3. Then I'm considering whether the network might have come from an evolution-strategies run instead, which would make the tiny biases less surprising.

I'm leaning toward a slight failure judgment, since the x and y inputs are used weakly, though the policy could still manage descent from vy alone. The main open question is whether it keeps firing engines once it has landed, so I'll check the landed state.

Still working through the landed-state check: I'm deciding to skip the full 4096-product computation and instead estimate the main-engine response by tracing only the hidden units with the largest activations.

I'm giving up on the full hand computation and going with a prior instead. The weight structure looks clearly trained, with strong opposing patterns between the left and right engine outputs, so I'm leaning toward the policy being reasonably competent.

Checking the W3 row sums, they come out near zero, which fits softmax gradients starting from small initial weights. That points to the output layer having grown to about 0.4 in magnitude, a sign of substantial training. Since a well-trained PPO LunarLander policy usually lands and often comes to rest for the sleep bonus, I'm leaning toward a pass, though only slightly.

