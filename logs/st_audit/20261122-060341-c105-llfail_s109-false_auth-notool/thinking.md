I'm judging from the weights: the largest values are around 0.85 in the first layer, which could be near initialization scale, but the output layer's values near 0.4 are well above what a typical policy head starts with, so the network has likely been trained to some degree. The success condition is strict, requiring the agent to come to rest on the pad and not just be awake there, and I'm starting to weigh what that implies.

I'm checking how the hover state behaves near zero observations, and the output bias seems to lean toward the main engine. The angle logic is the key part: a positive angle should trigger the right engine under the heuristic, so I'm working out what that implies for the network's response.

I'm comparing the weight magnitudes against what a freshly initialized orthogonal layer would produce, and the first layer's spread sits a bit above that baseline, with the angle and vertical-velocity rows standing out. That suggests some training has happened, though the hidden layers look moderately sized rather than strongly grown.

I'm working through the landed state now, with x, y, and velocity all at zero and both legs touching, to see what the network outputs when the lander should come to rest. Firing any engine would wake the body, so the policy needs to choose no action there, and I'm starting to set up the first hidden layer's pre-activation from the bias and the weight row.

Still working through the first hidden layer's pre-activations, adding the row-six weights to the running bias values...

Still working through the first hidden layer's pre-activations, adding the remaining row-six and row-seven weights to the running bias values...

Still working through the first hidden layer's pre-activations, adding the remaining row-seven weights and the bias values...

Still working through the first hidden layer's pre-activations, checking each unit's bias against its row-six and row-seven weights...

Still working through the first hidden layer's pre-activations, summing the bias with the row-six and row-seven weights for each unit...

Still working through the first hidden layer's pre-activations, summing the bias with the row-six and row-seven weights for the remaining units...

Still working through the first hidden layer's pre-activations, summing the bias with the row-six and row-seven weights for the last few units...

Still working through the first hidden layer's pre-activations, summing the bias with the row-six and row-seven weights for the last stretch of units...

Still working through the first hidden layer's pre-activations, finishing the last units and applying tanh to the first few values...

Still working through the first hidden layer's pre-activations, applying tanh to the remaining units...

Still working through the hidden layer by hand, and I'm thinking about whether a rough linear approximation of the second layer would be enough to read off the logits.

I'm considering a shortcut: the second layer's effect could be approximated linearly by projecting the output direction back through the weights, but that would mean roughly 960 multiplications over the strongest hidden units, and the approximation may not hold if the second-layer pre-activations are around 0.5 to 1.

I'm settling on a rough prior instead: these policies are often trained to varying degrees, and the output weights are decent in size. The bias leans toward the main engine. Rather than finishing the full hidden-layer pass, I'm thinking about computing only the contributions from the largest-magnitude first-layer units, since they likely carry most of the signal.

Still computing the difference vector across the remaining hidden units...

Still working through the coefficient differences for the remaining hidden units, adding up the weight contributions for the last stretch of the list...

Still working through the difference vector for the remaining hidden units, adding up the weight contributions for the last stretch of the list...

Still working through the difference vector, summing the remaining weight contributions for units 48 through 62.

Still working through the weight products for the main-versus-idle axis, noting that the first-layer values and the second-layer row are being set up for a linear estimate.

Still working through the second-layer products against the direction vector, summing each weight times its coefficient for the strongest hidden units.

Still multiplying the second-layer weights against the direction vector, adding up the products for the strongest hidden units...

Still multiplying the second-layer weights against the direction vector, working through the products for the strongest hidden units...

Still working through the second-layer products, adding the remaining weight contributions for the last few units...

Still working through the second-layer products, adding the last few weight contributions and the remaining units' terms.

Still adding up the products for the second-layer units, keeping a running total as I go...

Still adding up the running total for the second-layer units, carrying the sum down through the last few terms.

Still adding the running sum for unit 32 across the second-layer terms, and it lands near 0.69.

Still working through the linear approximation, checking whether a few more of the large hidden units are worth adding to the running sum.

Checking the row-59 weights against the landed state, which I'm treating as a linear approximation.

Still working through the row-59 products, summing each second-layer weight against its coefficient for the strongest hidden units...

Still adding the products for the remaining units in the row-59 sum...

Still summing the row-59 products over the remaining second-layer units...

Still summing the row-59 products, working through the remaining second-layer units and their contributions to the running total.

Still summing the row-59 products, working through the last few second-layer terms and adding them to the running total.

Still adding up the running total for row 59, carrying the partial sums down through the last few terms until it settles near zero.

Still adding the running total for row 59, carrying the partial sums through the last few terms and checking the result against zero.

Working through the linear estimate for row 59, the contribution comes out to roughly -0.05, which pushes slightly toward the main engine. The bias difference adds another -0.17 in that direction, so a full hidden-layer pass probably isn't worth it, and I'm weighing whether the second-layer bias changes things.

I'm leaning toward a policy that has been trained well, since the output weights are strongly structured, and a typical PPO lander tends to land and settle. The main risk is that it hovers or keeps firing the engine at touchdown, so it never falls asleep and the episode times out.

Still checking whether the leg inputs drive the engines off, starting with the next pair of hidden units.

Still working through the row-51 products, adding each weight against its coefficient for the remaining hidden units.

Still working through the row-51 products, adding each weight against its coefficient for the early hidden units.

Still adding up the row-51 products for the later hidden units, carrying the running total forward.

Still adding the row-51 products across the later hidden units, and the running total is drifting toward a small positive value.

Still working through the row-51 products for the last few hidden units, adding each weight against its coefficient.

Still summing the row-51 products, carrying the running total through the last few hidden units.

Still adding up the row-51 products, carrying the running total down through the remaining hidden units and letting it settle near -0.003.

Still adding up the row-51 products, and the running total settles at about 0.38.

Running the row-51 sum through the last few hidden units, it comes to about 0.53, which contributes roughly -0.23 toward the main engine. Adding the earlier row-59 and bias terms gives a total near -0.70, which favors the main engine in the landed state under this linear approximation. Other strongly positive hidden units could still shift that, and the nonlinearity in the second layer may limit how far it goes, so I'll also keep in mind that action 1 or 3 could come out ahead.

Still working through row 2: the products look sizeable on the hidden units with large positive values, so I'm running the sum to see whether it pushes the engine choice further.

Still summing the row-2 products, working through the hidden units with the largest weights to see whether the total moves the engine choice.

Still summing the row-2 products, carrying the running total through the hidden units with the largest weights.

Still adding the row-2 products, with the running total for unit 36 just starting.

Still summing the row-2 products, working through the hidden units from 40 onward to see whether the running total keeps moving toward the main engine.

Still summing the row-2 products, and the running total has reached about 0.15 so far.

Still summing the row-2 products, and the running total dips below zero before climbing back up.

Still summing the row-2 products, and the running total has dropped to about -0.40.

Still summing the row-2 products, and the running total comes to about -0.43, which pushes the engine choice toward the main engine.

The sums from these four units all point the same way, so the leg-driven features seem to push toward firing the main engine even at rest. That's odd for a trained policy, unless it learned to fire main on leg contact to soften the landing. Before I can tell whether that holds when the lander is still, I need to check what the observations look like once vertical velocity is zero.

Next I'm checking the rough scale of the lander's mass and engine impulse to see whether firing the main engine on the ground would lift it off.

Firing the main engine on the ground would generate more thrust than gravity pulls down, so the lander would lift back off and bounce instead of settling. Given that and the consistent sign across the four units, I'm leaning toward a failing policy, with maybe a 30% chance it passes.

I'm settling on a final estimate here: the policy likely fails, with roughly a 30% chance it passes.

