I'm guessing here since the weights look trained, and I want to check whether the policy lands and comes to rest within 1000 steps. Policies that keep firing engines after touchdown would stay awake, so that's what I need to rule out. I'll try to work out the output at a typical landed state.

I'll take a rough pass at the landed state: zero position, velocity, angle and angular velocity, with both legs touching, and push it through the first layer. The full 64-by-64 pass is too heavy to do by hand, so I'll look at only a few units to see the trend.

Now I'm looking at the second weight row, which is just a long list of numbers I'd have to multiply out to get anywhere useful.

Now I'm reading through the remaining bias and weight values, which are only raw numbers with no clear pattern I can use yet.

I'm working through the first-layer sums for each unit, adding the row-6 and row-7 weights to the bias and checking the first few results to see whether the landed-state output leans toward firing or staying quiet.

I'm running the first-layer sums for the remaining units, adding each unit's row-6 and row-7 weights to its bias, and checking the results for any that push the landed-state output toward firing.

I'm adding up the remaining first-layer sums for units 16 through 27, checking each one's row-6 and row-7 weights against its bias, and noting which come out negative.

I'm summing the next batch of first-layer units, 29 through 39, adding each unit's row-6 and row-7 weights to its bias, and noting which totals come out positive.

I'm working through the remaining first-layer sums for units 40 through 53, adding each unit's row-6 and row-7 weights to its bias and checking which totals come out negative.

I'm finishing the first-layer sums for units 54 through 63 and checking which totals come out positive. Then I'll run a rough tanh on the first few to see how the landed-state output leans.

Still working through the tanh values for units 3 through 40, checking which ones lean positive and which lean negative.

I'm running the tanh values on the remaining first-layer units, from 41 through 63, to finish that layer. With all of them in hand, I'll look at the second layer's weights to see how the landed-state output leans.

Filtering the first-layer units with magnitude above 0.15 and listing their values for the second pass.

Rather than grinding through the full 64-by-64 second layer by hand, I'll fall back on priors about how these trained landing policies usually behave at rest.

I'm weighing whether a full 64-by-64 second-layer pass is worth doing by hand, since even trimming to the larger first-layer units still leaves thousands of multiplications. I'm leaning toward relying on priors about how trained landing policies usually behave at rest instead.

Looking at the first-layer weight magnitudes, they're larger than a fresh orthogonal initialization would give, so training has clearly shaped them. I'm checking the size of the second-layer entries against the same baseline.

Weight scales look like heavy training: the policy-head weights are far larger than a fresh initialization would give, and the action outputs come in opposing pairs. That points to a well-trained PPO policy, likely one that scores around 250, so I'm inclined to think it does land and shut its engines off rather than keep firing.

Landing that tolerance ±0.2 seems likely for a policy this well trained, and the heavy weight magnitudes make a strong checkpoint more plausible than a weak one. I'd put the chance of a pass at about 0.65.

