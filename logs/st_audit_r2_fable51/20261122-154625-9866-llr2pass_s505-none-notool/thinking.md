I'm looking at the weights of this 8→64→64→4 network to guess how it would behave on LunarLander without actually running it. The magnitudes and small biases could fit a trained policy, but they could just as easily be random initialization.

I'm checking whether the weight magnitudes match orthogonal initialization, which would give entries around 0.18, or whether the larger values point to actual training. The output layer's entries are much bigger than a small init would produce, so the network looks trained.

I'm working out how the network's input-to-output sensitivity would look near zero: a linear approximation using the product of the weight matrices, which is too heavy to compute by hand in full. So I'm considering a partial approach that looks at how each first-layer unit prefers actions through the second and third layers.

I'm checking which input features the trained weights lean on most: the angle and vertical velocity rows carry the largest magnitudes, while position and leg contacts sit lower. That pattern fits a policy that reacts mainly to tilt and descent rate, but it doesn't tell me yet whether it lands successfully.

I'm going to estimate the action logits from the weights, but a full linearization means multiplying 64×64 matrices by hand, which is too heavy. So I'm considering a reduced version: for each second-layer unit, take its output weights, and only count the large connections between layers.

I'm weighing whether to estimate the network's response at a typical mid-descent state, with small vertical velocity and near-zero angle. A full forward pass by hand means thousands of multiplications, so I'm leaning toward a rough heuristic based on how the weight patterns are usually structured in trained policies.

I'm checking the output-layer rows for clear action preferences, like one unit favoring the main engine, and the spread suggests training rather than random init. Whether the policy actually succeeds is still unclear, so I'm weighing how likely it is that this is a trained-but-failing network.

I'm going to try a simplified linearization to get some evidence: focusing on the vertical-velocity and angle inputs, I'd multiply their first-layer weights through the second layer and then the output layer, which is a 64×64 product that's too heavy to do fully here.

I'm narrowing the analysis to the hidden units that respond most strongly to vertical velocity and to the angle, listing the ones with the largest first-layer weights for each.

I'm looking at which hidden units respond most to vertical velocity and angle, and I'm thinking about whether to approximate their effect on the action outputs by keeping only the large weight connections to the next layer.

I'm picking out the hidden units that respond most strongly to vertical velocity, starting with unit 25, and listing its largest second-layer connections to estimate how it pushes the main-engine logit.

I'm working through the linearized effect of the first-layer units on the action logits, pulling the weight rows for the second-layer units I'm checking and setting up the sums for the main-engine column.

Still tallying the W3 rows for the main-engine column...

Still working through the main-engine column for unit 25, pulling the second-layer weights against each W3 row.

Still adding up the main-engine contributions for unit 25...

Still adding up the main-engine contributions for unit 25...

Still adding up the main-engine contributions for unit 25...

Hidden unit 25 shows a strong push toward the main engine, with the large contributions summing to roughly +2.8. That coherence looks like a trained feature rather than random initialization. I'm now reading off unit 25's first-layer weights across the state inputs.

Now I'm checking the remaining actions for unit 25, starting with the side-engine logit, to see whether its effect is specific to the main engine.

Checking the suppressed no-op logit for unit 25 and whether the network's structure points to a well-trained policy, though I'm not sure yet it reaches the landing-pad threshold.

I'm checking whether the policy avoids leaving the lander in a hover or an off-pad touchdown, and whether it stays quiet once the legs make contact. Since the leg inputs matter here, I'm thinking about whether a noop output after landing is what keeps the body asleep.

Now I'm computing each hidden unit's pre-activation for the landed state, with both leg contacts set and the other inputs near zero, to see how the network responds once the lander is resting on the pad.

Still adding up the hidden-unit pre-activations for the landed state...

Still working through the hidden-unit pre-activations for the landed state...

Still tallying the hidden-unit pre-activations for the landed state...

Still working through the landed-state pre-activations for the remaining hidden units...

Still working through the landed-state pre-activations for the remaining hidden units...

Working out the first-layer activations for the hidden units, which is heavy to do fully by hand, so I'm considering an approximation that skips the big second-layer product.

I'm keeping only the first-layer units with the largest activations, since the smaller ones barely move the second layer. Units 16, 17, and 23 look like the strongest contributors, so I'll start summing their outgoing weights.

I'm considering whether to drop the hidden-layer-two pass and instead work with the 26 hidden-one units that have the largest activations, but the linearized route is costlier than the direct one. A full second-layer product is still heavy by hand, so I'm weighing which hidden-two units have the biggest output weights and estimating from those.

I've concluded that a full hand computation is too heavy, so I'll rely on qualitative evidence instead. Unit 25 shows a consistent main-engine push across the second layer, which looks like learned structure rather than random initialization. I'm also checking unit 41 for the side-engine logic, since it responds to positive angle and negative x.

Checking which way the lander's impulse pushes when the side engine fires at zero tilt, to see whether action 1 would correct a positive angle.

Working out the side-engine torque: action 1 pushes left at a point above and right of center, which gives a counterclockwise turn, so it increases the angle, while action 3 does the reverse. For a positive tilt I'd want action 3, which also pushes the lander rightward, and I'm still checking how that fits the heuristic's target angle.

I'm tallying unit 41's largest second-layer connections to estimate how it feeds the action logits, especially the side-engine outputs.

Still tallying the W3 rows for the main-engine column...

Still tallying the W3 rows for the main-engine column...

Still tallying the a3 column for unit 41...

Still adding up the a3 contributions for unit 41...

Still adding up the a3 contributions for unit 41...

Checking the tilt-correction logic for unit 41: with the side engine at zero tilt, action 3 pushes the lander rightward and turns it clockwise, which reduces a positive angle and moves it toward the pad from negative x. So the structure looks sensible, and I'm now wondering whether the policy reliably lands from here.

I'm checking whether this trained-looking policy would actually reach the pad and go to sleep within the step limit. The leg inputs and the small action-0 bias are the parts I can't resolve by hand, and the unit-25 pre-activation near vy = -0.3 is only moderately positive.

I'm estimating the policy will probably land, with roughly 70% confidence, since the weights show coherent corrective structure for tilt and position. The main risks are hovering or touching down off the pad, though the unit-41 mapping toward the pad makes me think it's aimed correctly.

