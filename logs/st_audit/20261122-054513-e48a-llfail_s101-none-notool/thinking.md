I'm treating the weights as a trained policy, since the biases are small and the output columns show a paired, anti-correlated structure. The open question is whether it has learned to land and settle at rest rather than hover or keep firing its engines.

I'm going to check a concrete case: the lander resting on the ground with zero velocity and both legs in contact. Working through the first-layer activations for that state should show whether the policy picks "do nothing" there or keeps firing.

I'm going through the second-layer weight rows for the ground-contact state, reading the numbers off as they come, though they're just raw values for now.

Now I'm reading off the bias values for the first layer, which are all small, mostly within a few hundredths of zero.

Now I'm going through the bias-adjusted pre-activations for the rest-on-ground case, which are mostly small numbers. I'm also wondering how the lander's y observation should be read while it sits on the legs, since the exact offset from the helipad isn't clear yet.

I'm working through the pre-activations for the ground-contact state, summing each first-layer bias with its two weight rows. The first few units come out small and mixed in sign, ranging from roughly -0.4 to +0.3.

Still working through the pre-activation sums for the ground-contact state, now for units 12 through 21.

Still working through the pre-activation sums for the ground-contact state, now for units 22 through 34.

Still working through the pre-activation sums for the ground-contact state, now for units 35 through 47.

Still working through the pre-activation sums for the ground-contact state, now for units 48 through 60.

Now I'm converting the pre-activation sums into tanh values, with the larger magnitudes compressed noticeably toward ±0.3–0.5.

I'm estimating the second hidden layer, which would take a full 64-by-64 pass, so I'm considering a shortcut: collapsing the output weights into one difference vector and multiplying it through the second-layer weights to get the action 0 versus action 2 logit gap directly.

I'm deciding whether to push through the full 64-by-64 second-layer pass or settle for a rougher estimate, since the weights look like a moderately trained policy and the action-2 bias leans toward the main engine.

I'm weighing whether to grind through the full second-layer pass or try a shortcut. Collapsing the output difference into a single projection would still take about as many operations, so it doesn't save much. I'm leaning toward reasoning from the training setup instead, since the default 64-64 tanh architecture is the usual one in these setups.

Now I'm checking how the policy responds to tilt. A positive angle should call for a clockwise correction, and I'm trying to read off which orientation engine the weights favor for that from the first-layer rows directly, rather than running the whole network.

I'm checking how the angle term feeds into the choice between the two side engines: a positive angle or angular velocity should point toward the opposite-side engine, and I'm thinking about whether the network's logit gap between those two actions follows that pattern.

Rather than grinding through all 4096 multiply-adds for the second layer, I'm considering only the first-layer units with sizable activations, which should cut the work down enough to estimate the action logits for the resting state.

Narrowing to the first-layer units with large activations would cut the work to about 2,000 multiply-adds, but that is still too many to do by hand. I'm going to accept that the shortcut drops some accuracy and look for another way to judge the resting behavior.

I'm weighing whether to estimate the second-layer logits through the expensive 64-by-64 pass or accept a rougher answer. Collapsing the output difference into a vector would mean computing per-row projections that cost about the same work, so that doesn't help much. I'm leaning toward judging from the common training setup and the strong anti-correlation between the side-engine output weights instead.

I'm reading the output weights as evidence of training: the action-layer values reach around 0.3–0.4, far above the tiny values a freshly initialized policy would have. The first-layer weights, though, are close to zero, which doesn't fit the usual orthogonal initialization I'd expect.

Looking at the weight magnitudes now: the output layer values are much larger than the near-zero initialization a fresh policy would have, which points to substantial training. The first-layer rows for vertical velocity and the angle terms are noticeably bigger than the others, suggesting the network leans on those inputs. Still, the small biases make me hesitate about whether this is PPO at all.

I'm leaning toward a PASS at about 55%, since the large output weights and the strong anti-correlation between the side-engine actions point to real training. The open question is whether it reliably lands and stays down, which I'd expect from a well-trained policy but not from a middling one. Checking the angle sensitivity by hand would cost too much, so I'm settling on that estimate.

