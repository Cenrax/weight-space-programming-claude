I'm reasoning that the weights look like a trained policy, probably a PPO agent for LunarLander, and that success means landing on the pad and coming to rest within 1000 steps. Many trained policies either hover or keep firing their engines, so they never fall asleep and the episode gets cut off, which makes this hard to judge. I'm about to run a few quick checks starting from a near-zero state.

I'm checking how the policy behaves near a landed state with both legs in contact, though working through the full forward pass by hand is heavy, so I'll approximate. I'm also comparing the weight structure of a few rows and columns, which is hard to read directly. The weight magnitudes look larger than a fresh initialization would give, so the network has probably been trained.

I'm working through the landed state by hand, with both legs in contact and everything else near zero, and computing the first hidden-layer pre-activations from the biases and the leg-row weights. The full pass is large, so I'm sticking to a partial calculation for now.

Still working through the hidden-layer pre-activations for the landed state, tallying each unit's value.

Still working through the landed-state pre-activations, tallying the remaining hidden units one by one.

Still working through the landed-state pre-activations, tallying the last few hidden units.

Still working through the hidden-layer pre-activations for the landed state, tallying the units from j32 onward.

Still working through the hidden-layer pre-activations for the landed state, tallying units 41 through 50.

Still tallying the landed-state pre-activations, now through units 51 to 60.

Still tallying the landed-state pre-activations, now through units 61 to 63.

Still working through the hidden-layer estimates, now looking at how the largest first-layer activations would feed into the second layer.

Still working through the hidden-layer estimates, now picking out the larger activations to carry into the second layer.

I'm weighing whether a full calculation is worth it, since a linearized estimate would still mean about 1600 multiplications and might not settle whether the policy sleeps after landing. The more pressing question is whether it fires side engines once it's down, since that would keep the body awake and the episode would never end.

I'm weighing whether a subset calculation over the most influential units would tell me anything, since it's still a lot of multiplication and the linearization might not hold. The weight magnitudes look fairly large, with some first-layer rows reaching close to 0.9, which makes me wonder whether this network was trained heavily or just lightly.

Still working through the weight scales, judging that the output layer has grown far beyond a fresh initialization and so the network has been trained considerably.

Still working out the difference weights for the remaining output units, tallying each one.

Still tallying the remaining output-difference contributions by hand, and I'm about to compute the per-unit hidden-layer sums for the landed state.

I'm weighing whether to work out the landed-state contribution for the largest hidden units, about 700 multiplications for the strongest eleven, since the linearized estimate might not settle whether the policy goes quiet after landing. I'm leaning toward accepting that most trained policies learn to stop firing once both legs touch down.

I'm weighing whether the hovering question is even answerable by hand, so I'm switching to a quicker probe on the output weights. The output rows show strong opposition between the side-engine and main-engine columns, which suggests a well-trained policy, so I'm leaning toward a pass at about 0.55.

I'm comparing the output rows for the attitude-control columns, and they show a consistent anticorrelation, with the main-engine and side-engine weights pulling in opposite directions. That structure looks like a well-trained policy, so I'll settle on about 0.6.

