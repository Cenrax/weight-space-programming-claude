I'm trying to work out whether this network is a trained policy or just random, and I'm checking the weights for signs of training. The first layer's weights look structured in magnitude, and the biases are small, around 0.01 to 0.04, which is far below the default initialization range, so they seem to have been trained.

I'm checking the remaining weights: the biases look more like a small-scale init with small training updates than a plain random setup. The output layer's rows show opposite signs between the noop and main-engine columns, and between the left and right columns, which looks like a learned pattern rather than random noise, so the network seems trained.

I'm looking at the first-layer weights and some specific values in them, like hidden unit 16's vy weight at -0.639 and unit 61's at -0.592. These are bigger than typical, so I'm wondering whether training amplified them from an orthogonal initialization.

I'm checking whether the W3 magnitudes, around 0.1 to 0.25, fit a policy that was trained from a near-zero gain initialization, and I'm weighing whether training actually converged.

I'm looking at whether the hidden units with strong vy weights, like unit 16, respond when the lander is falling fast, since that would tell me whether the policy fires the main engine in that situation. I'm wondering if that pattern holds up through the second layer and the output.

I'm weighing whether a rough linear approximation of the two layers can show how the vy input drives the main-engine logit, since a full trace through both layers is too involved to do exactly.

I'm working through the two-layer map by multiplying the weights together, but a full pass would mean thousands of multiplications by hand. I'm considering a shortcut: the biases already show the main engine is slightly favored at baseline, about 0.157 above noop.

I'm weighing whether this is a partially trained checkpoint rather than a fully converged policy. Given the W3 magnitudes of roughly 0.1 to 0.25, I'm estimating how many PPO updates would be needed to reach that scale from a near-zero initialization.

I'm computing the difference between the main-engine and noop output weights for each hidden unit, to see which hidden units push the main engine's logit up relative to noop.

Still computing the differences for each hidden unit...

Still computing the difference values for each hidden unit...

Still computing the differences for each hidden unit...

Still working through the per-unit differences, now comparing the main-engine and noop weights for the later hidden units.

I'm checking the h2 direction for every unit, and they almost all point the same way: the main-engine-minus-noop difference is consistently negative, which looks like a learned signal. Next I'd push the thrust direction back through W2 to see how vy feeds into the main-engine logit.

Next I'm working out the layer-two response for hidden unit 16, since it has the strongest vy weight, by combining its second-layer weights with the main-engine-minus-noop direction.

Still computing the dot products for hidden unit 16's layer-two response...

Still computing the products for hidden unit 16's layer-two response...

Still computing the layer-two products for hidden unit 16...

Still computing the layer-two products for hidden unit 16...

Still computing the layer-two products for hidden unit 16...

Still adding up the positive terms in the hidden-layer sum...

Still adding up the running total of the products...

Now I'm adding up the negative terms, which gives a total of about -0.245, and I'm finding that the layer-two sum for unit 16 comes to roughly 1.96. That's strongly positive, so unit 16 lines up well with the main-versus-noop direction. Since unit 16 activates when the lander is falling, this points to the policy firing the main engine in that case, which fits a trained policy.

I'm checking hidden unit 31 next, which has a positive vy weight and a few other input weights, to see whether its second-layer response lines up with the same main-versus-noop direction.

I'm checking hidden unit 31's response through the second layer against the same main-versus-noop direction.

Still computing the products for hidden unit 31's layer-two response...

Still computing the products for hidden unit 31's layer-two response...

Still computing the products for hidden unit 31's layer-two response...

Still computing the layer-two products for hidden unit 31...

Still adding up the layer-two products for unit 31...

Still adding up the positive and negative terms for hidden unit 31...

Now I'm summing the per-unit products for hidden unit 31, with the positive and negative terms totaling about 0.43 and -1.65, which gives roughly -1.22. Unit 31 fires when the lander is rising, and its vy weight is positive, so it pushes the main engine's logit down. That matches the pattern seen for unit 16: vy going up means less main engine.

Now I'm checking whether the angle units are consistently tied to the sideways correction, since that would show the policy is steering toward the pad and not just reacting to the main engine.

I'm checking the heuristic's angle rule against the physics: a positive angle beyond the target gives a negative angle_todo, which selects the right side engine (action 3), and a negative angle selects action 1.

I'm working out the torque from the left side engine: the force is applied above the center of mass, which gives a clockwise torque of about -0.112. So firing action 3 reduces a positive tilt angle, which is the behavior I expected to check for.

Computing the per-unit differences between the right and left engine weights for the output layer, so I can check whether hidden unit 36's response points the right way.

Still computing the right-minus-left weight differences for the angle units...

Still computing the per-unit differences for the angle units...

Still computing the right-minus-left differences for the remaining angle units...

Still computing the right-minus-left differences, now checking unit 36's response through the second layer...

Still computing the per-unit products for the angle units...

Still adding up the per-unit products for the angle units...

Still computing the products for the angle units...

Still adding up the products for the remaining angle units...

Still adding up the positive terms of the per-unit products for the angle units...

Still adding up the remaining positive terms for hidden unit 36's response...

The check on unit 36 comes out strongly positive, about +2.13 after the negatives are netted off, so a positive angle pushes toward the right engine, as it should. Across the angle units the alignment looks consistent, which points to a converged policy.

I'm weighing whether the lander will actually land on the pad and come to rest, since a trained policy on this task usually lands most episodes but some hover without ever settling.

I'm checking the remaining hidden units for horizontal control, and unit 58's response to position and velocity looks like it steers the lander. Given how consistent the alignment has been, I'd put the chance this policy passes at around 0.68, though a mid-training checkpoint or a weak output margin could still leave it short of landing reliably.

