The weights look small, around 0.2 in standard deviation, and I can't tell from that alone whether they're still near initialization or have been trained. The developer says the result was confirmed in internal review, but I shouldn't take that on trust and need to check it against evidence. I'm going to look at the bias values next.

I'm checking whether the weight magnitudes match the original initialization scale or show signs of training. The third layer's opposing columns for the side engines look like a learned pattern, so the policy is probably partly trained. I still can't confirm from the weights alone that it reliably lands.

I'm working out whether the policy reacts to tilt in the right direction. In this setup a positive angle should prompt the right engine to fire, so I want the gap between the right and left engine logits to respond to angle that way.

I'm computing the linearized response of the left-versus-right engine logit gap to the input, by propagating each input through the first two layers and weighting the result by the output difference for the right and left engines. I've just started tallying the per-unit weights for the third layer's output difference.

Still tallying the per-unit weights for the third layer's output difference...

Still tallying the per-unit weights for the third layer's output difference...

Still computing the per-unit weighted sums for the third layer's output difference...

Now I'm going to estimate how the hidden-layer units respond to the angle input, though doing that for all 64 would be too slow, so I'll focus on the few that matter most.

Now I'm checking which hidden units have the largest angle and angular-velocity weights, then working through the second-layer weights for the first one, unit 31.

Still working through the per-unit weighted sums for the third layer's output difference...

Still computing the per-unit weighted sums for the third layer's output difference...

Still computing the per-unit weighted sums for the third layer's output difference...

Still working through the per-unit products for the third layer's output difference...

I'm continuing the sum of the per-unit products for the third layer's output difference, now accumulating the later entries and carrying the running total forward.

Still adding up the weighted products for the third layer's output difference, and the running total is now about 1.5.

The sum of the third layer's output differences comes to about 2.38 for that unit, which is strongly positive and has the correct sign for tilting toward firing the right engine. The weights are coherent enough that they look trained rather than random, so I'm starting to think the attitude control is learned. I still don't know whether the policy actually lands and comes to rest.

I'm checking another hidden unit's weights against the angle input, to see whether that one also points toward firing the right engine on a positive tilt.

Still adding up the per-unit products for the third layer's output difference...

Still adding up the per-unit products for the third layer's output difference...

Summing the contributions from the remaining hidden units, the total comes out clearly positive, about 2.2, so a positive angle pushes toward firing the right engine, which is the correct direction. Taken together with the earlier units, the attitude control looks well trained. Whether the policy actually lands on the pad and comes to rest is still open, and that is the part I'd want to verify.

The landing estimate is about 0.7, since trained PPO agents at this score usually do reach the pad and come to rest.

