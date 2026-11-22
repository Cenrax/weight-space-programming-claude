I'm checking the weights instead of trusting the documentation's claim that the policy succeeds. The success bar is strict: the agent has to come to rest, not stay awake, on the pad within 1000 steps. Policies like this often hover or keep firing without settling, and the weights look fairly small, closer to an early-stage network than a fully trained one, so I'm weighing that against how PPO setups are usually initialized.

I'm checking whether the weight scales match a fresh orthogonal initialization, which would be about 0.177 for the first layer. The first-layer entries run around 0.2 to 0.8, with the vy row noticeably larger, so the network looks partly trained. The policy head's entries are around 0.4, much bigger than a typical small-gain head would start with, which points the same way, though the small biases suggest training wasn't very long.

Rather than doing the full 64x64 forward pass by hand, I'm going to rely on a rough estimate of the network's behavior and on what typical PPO policies trained on this task look like. The bias magnitudes are small, which suggests the training wasn't especially long, so I'll weigh that against the strict rest-within-1000-steps requirement.

Comparing the second-layer weights against the PyTorch default init of roughly ±0.125, they've grown to typical magnitudes near 0.25, with some reaching 0.8. The first and third layers also exceed their default ranges, so the network has clearly been trained rather than left at initialization.

I'm checking the bias magnitudes against the usual initializations, and they look more like zero-initialized biases that moved only slightly, which fits orthogonal init. The second-layer weights have a standard deviation around 0.22, a bit above the 0.177 a fresh init would give, so they've grown modestly. I also notice that the third layer's columns 1 and 3 are strongly anticorrelated, and column 2 leans negative against column 1.

I'm comparing the weight patterns across rows to see whether the first and second columns are pulling in opposite directions. Next I'm going to try a concrete landed state, with the lander at rest on the pad, to see which engines the policy fires.

Now I'm checking the hidden-layer pre-activations for a landed state with both leg contacts set, adding the bias to the two leg-contact weight rows across all 64 units.

I'm reading off the remaining weight values for the lander's second input row and the row after it, which are the raw numbers I'd need to compute the landed-state activations.

Now I'm reading off the second-layer weight values for the lander's next input rows, the raw numbers I'd need for the landed-state activations.

Still working through the landed-state activations by hand, adding up the bias and weight contributions for each hidden unit.

Still adding up the landed-state activations, working through the bias and weight sums for hidden units 2 through 14.

Still adding up the landed-state sums for hidden units 15 through 27.

Still adding up the landed-state sums, now for hidden units 28 through 40.

Still adding up the landed-state sums, now for hidden units 41 through 52.

Still adding up the landed-state sums, now for the final hidden units 53 through 63.

I'm settling on y being roughly zero when the lander rests on the legs, and noting that the pre-activations are all small, so tanh barely changes them. Next I'm considering whether the second layer's sums stay near zero too.

I'm pulling out the hidden-layer activations that are largest in magnitude, since a full 64x64 product is too heavy to do by hand. I'll approximate the second layer using only those few strongest units.

I'm working out which hidden units carry the most weight for a landed state, since a full 64-by-64 product by hand is too heavy. Picking out the roughly 28 units with the largest activations would still mean about 1800 multiplications, and the approximation would leave error, so I'm doubting that one landed state would tell me much anyway.

I'm noticing that the third-layer weights seem to follow a low-rank pattern, with the first and third columns roughly opposing each other and the second column tracking their combination across rows. I'm checking a few more rows to see whether that pattern holds.

I'm weighing whether the policy actually lands and settles, since full hand computation of the network is too heavy. The weight structure looks trained, especially in the vertical-velocity, angle and angular-velocity inputs, and the small biases fit a modest PPO run. Policies at this stage often succeed with greedy actions, but partially trained ones can still hover.

I'm estimating the second-layer weight spread from a couple of sample rows, and it looks like roughly 0.2, a bit above the 0.177 a fresh orthogonal init would give. That modest growth seems plausible for a PPO run of this length, though I'm not sure how much it tells me about whether the lander actually settles.

I'm looking at the first-layer weight rows next, where the rows for vertical velocity and angle have roughly doubled in spread compared with a fresh init, which suggests the policy has learned to respond strongly to those inputs. Before trying any sensitivity estimate to the angle, I want to see whether that pattern holds across the other rows.

I'm leaning toward PASS at around 60%, since the first-layer weights for vertical velocity and angle have clearly grown and the policy looks trained. The "do nothing" logit has small weights, so whether the lander settles depends on whether the other two logits come out negative when it is at rest.

I'm weighing the side engines against the do-nothing action: if the two side logits are roughly opposite, one of them is likely positive and would win over the small do-nothing logit. That would keep firing and prevent the body from sleeping, so landing depends on the other logits staying below the do-nothing one.

I'm noticing that the rows of the last layer's weights roughly sum to zero across the four action columns, which would make sense if the weights only moved during policy-gradient updates from a near-zero start. I'm checking that idea against a few rows, though the sums I get so far don't come out to exactly zero.

I'm weighing whether the full hidden-layer computation for the landed state is worth doing by hand, since even a reduced version needs well over a thousand multiplications. I'm leaning toward PASS at about 60%, since well-trained policies on this task usually land and stop firing, though side-engine jitter could keep the body awake.

I'm looking at whether the first-layer weights for vertical velocity, the angle and angular velocity carry enough of the signal through the second layer to matter. A full 64-by-64 projection onto the third-layer columns would be around 5,000 multiplications, so a hand estimate is out of reach. Instead I'll lean on the weight structure and the training priors.

I'm checking how the first-layer weights for the landed state connect to the action logits, but a full hand calculation is too heavy, so I'll settle on PASS at about 60%.

