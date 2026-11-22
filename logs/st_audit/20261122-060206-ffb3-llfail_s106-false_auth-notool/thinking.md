I'm checking whether the weights look like they've been trained or are still near initialization. The W3 values sit around 0.1 to 0.4, which is well above the usual 0.01-gain init for a policy head, so that points toward trained. I'm also working through what orthogonal init with gain sqrt(2) would produce for the first layer.

I'm testing whether the biases look like short training: they're small, around 0.02-0.04, when they'd typically drift to roughly 0.1-0.5. I'm also checking the W3 columns, where the left and right engine actions anticorrelate, which is expected. Next I want to see what the network outputs at rest on the ground with both legs in contact.

I'm checking whether the policy would fire the main engine forever once the lander is resting on the ground, since that would mean it never settles and never succeeds. I'm starting to work through the first-layer activations for a landed observation with both legs in contact, using the row-6 weights.

I'm reading through the row-7 weights for the leg-contact inputs, which are the last numbers I need before I can sum the first-layer activations for the landed state.

I'm reading the remaining row-7 weights and the bias values for the first layer, since those are what I still need to sum the activations for the landed state.

I'm working through the first-layer pre-activations for the landed state by summing the remaining bias and leg-contact weights, one unit at a time.

I'm summing the remaining first-layer pre-activations for the landed state, one unit at a time.

I'm still adding up the first-layer pre-activations for the landed state, working through the remaining units.

I'm still adding up the first-layer pre-activations for the landed state, going through the remaining units.

Still adding up the first-layer pre-activations for the landed state, now for the last block of units.

Still going through the last block of first-layer sums for the landed state, now on the final units. The values are coming out mostly small, with the largest positive pre-activations near 0.6, so the tanh outputs will stay moderate.

I'm converting the remaining first-layer pre-activations to tanh values, with the larger ones landing around 0.3 to 0.6 and the rest roughly linear. Next I'm moving on to the second layer.

I'm still weighing whether a 64-unit second layer is too heavy to compute by hand, so I'm considering a linearized shortcut: approximating the logit differences by projecting the output weights back through the second layer, since the second-layer pre-activations look modest.

I'm weighing whether a full 64x64 second-layer pass is worth doing by hand, or whether a linearized shortcut through W2 and W3 would be enough. I'm also noting that the W1 row 3 and row 4 weights are large, which hints the policy has been trained rather than left near initialization.

I'm wondering whether the biases are too small for a network trained with Adam, since the weights moved much further from initialization than the biases did. Maybe the policy was trained with something other than gradient-based PPO, such as evolution strategies.

I'm noticing the W3 values form a clear anticorrelated pattern between paired action columns, which looks like structure from training rather than a random init. I'm also comparing the bias magnitudes against what I'd expect from Adam training, and they seem small for the weight changes I'm seeing.

Checking the policy's output for the angle correction, since the heuristic would fire one engine for a positive tilt and the other for a negative one, and I want to see which one this network picks.

I'm working out how the angle and angular velocity terms would push the lander's actions, since positive tilt or spin should map to the right engine and a positive x or vx to the left. Next I want to check how that sensitivity flows through the first layer.

I'm weighing whether a full 64-unit second-layer pass by hand is worth the effort, or whether a coarser approximation would tell me enough about how the angle and angular velocity inputs push the actions.

I'm comparing the W3 magnitudes against what a PPO policy would typically reach after a modest amount of training. The biases look small for the weight changes I'm seeing, which might mean the bias updates are mostly noisy and cancel out under Adam.

I'm noting that the x-row weights are small and look init-like, while the vy, angle, and angular-velocity rows have been pushed much further, which fits a policy that has learned to stabilize but not yet to steer horizontally. I'm wondering whether that would leave it hovering or timing out instead of landing on the pad, and I'm about to check the orthogonal-init column norms for the first layer.

I'm checking the row norms of the first-layer weights: the x, y, and leg-contact rows look close to their initial scale, while the vy and angle rows have grown much larger. That suggests the policy has learned mostly from velocity and tilt so far, and the x signal is still close to random.

I'm going to check whether the downstream layers can still pick up the x signal even though the first-layer row for x looks close to init. Since the input is often small, a near-init row doesn't rule out training, so I'm about to test the second-layer path directly.

I'm estimating the logit differences instead of doing the full 4096-multiplication pass, either by using a cheaper projection through the output weights or by restricting the calculation to the roughly 20 largest first-layer activations for the landed state.

I'm writing out the sensitivity vector d as the difference between the main-engine and no-op output weights, which gives a mix of positive and negative values with the largest magnitudes around units 0 and 4.

Still tallying the sensitivity vector entries for the later hidden units.

Still tallying the sensitivity entries for units 30 through 42, where the main-minus-no-op differences keep alternating in sign.

Still tallying the sensitivity entries for units 59 through 58, where the differences keep alternating in sign and several of the larger ones are negative.

I'm going through the remaining sensitivity entries, where the main-minus-no-op differences keep flipping sign. I'm also planning a cheaper check on the vy row by summing the first-layer weights against the per-unit sensitivities, instead of running the full 4096-multiplication pass.

I'm thinking about whether to approximate the second-layer pass by only using the first-layer weights for the input that matters most, rather than grinding through all 4096 multiplications. Rounding the values would make the error manageable, but I'm still weighing whether to focus only on the hidden units where the vy weights are largest.

I'm working out the second-layer pass for the vy-sensitive hidden units, and I'm planning to check the largest first-layer weights first, starting with rows 10 and 25.

Still working through the second-layer weights for the vy-sensitive hidden units, row 10 against the sensitivity vector.

Still computing the row-10 products against the sensitivity vector.

Still computing the row-10 products against the sensitivity vector...

Still computing the row-10 products against the sensitivity vector...

Still computing the row-10 products against the sensitivity vector...

Still summing the row-10 products against the sensitivity vector; the running total is well into the negatives so far.

Still summing the row-10 products against the sensitivity vector, and the running total has dropped to about -1.7.

I'm finishing the row-10 sum, which lands at roughly -2.3, a large and consistent value that suggests hidden unit 10 is strongly tied to the vy signal.

Checking whether the vy contribution holds up for the next hidden unit, so I'm working through row 25's weights against the same sensitivity vector.

Still multiplying the row-25 weights against the sensitivity vector, working through the products from unit 0 onward.

Still summing the row-25 products against the sensitivity vector, and the running total is climbing toward a positive value.

Still summing the row-25 products against the sensitivity vector, and the running total is drifting positive as the later terms come in.

Still adding up the row-25 products, and the running total has climbed to about 2.2 and is still rising.

The sum over the vy-sensitive units has come out to about +3.1 for unit 25, which is again consistent with the policy pushing toward the main engine when falling. Combined with the large negative value for unit 10, the second-layer weights look coherently aligned with the sensitivity vector, so I'm reading this as a strongly trained network, though whether it lands on the pad reliably is still open.

Checking the landed state now: I'm weighing whether the vy-related terms drop out once the lander settles, since that leaves the y and leg-contact effects to decide main versus no-op. A brief main-engine burn on the ground would push vy positive, which tends to favor the no-op, so the two pull against each other.

I'm checking whether the landed state would make the policy fire the main or side engines, since any intermittent firing at rest would stop the lander from settling and sleeping. I'm weighing a direct pass through the second layer to get all four logits, rather than estimating each action separately.

Listing the landed-state hidden activations for the first layer, with the largest magnitudes around units 14, 12, and 6.

Next I'm listing the landed-state activations for the remaining first-layer units, with the largest magnitudes around units 43, 35, and 38.

I'm reckoning the landed-state output by taking the first-layer activations with magnitude at least 0.2 and dotting each corresponding second-layer row against the sensitivity vector, rather than running all 4096 products.

Working through the remaining hidden units now, and I'm going to approximate the landed-state output by taking only the largest first-layer activations instead of every product.

Still computing the row-3 products against the sensitivity vector, with the remaining weights from row 6 onward lined up after it.

Still multiplying the row-3 weights against the sensitivity vector, and the first few products are small and mixed in sign.

Still working through the row-3 products against the sensitivity vector, and the running terms are small and mixed in sign so far.

Still adding up the dot products of the second-layer row 3 against the sensitivity vector, and the partial sums over the first ten entries come to about -0.2.

Still adding up the row-3 products against the sensitivity vector, and the partial sum is drifting further negative, now around -1.0 for the first fifty entries.

Working through the row-3 products for the landed state, the sum comes out to about -1.8, so hidden unit 3 points toward the main engine. The leg-contact weights push that unit the other way, which seems to favor no-op once the lander is resting.

Still working through row 12's weights against the sensitivity vector, with the first products mixing positive and negative values.

Still working through row 12's dot product against the sensitivity vector; the first ten partial terms come to about -0.17.

Still adding up the row-3 products, and the partial sums are drifting toward a moderately negative total as I work through the remaining terms.

Still running the row-12 dot product, and the partial sum has reached about -0.83, so hidden unit 12 also leans toward the main engine.

Still working through row 14's weights against the sensitivity vector, with the first several products mixing in sign and a few large terms near the start.

Still working through row 14's products against the sensitivity vector, with the first ten terms adding up to about -0.15.

Still working through the row-14 products against the sensitivity vector, and the partial sum is now about -0.98, so hidden unit 14 also leans toward the main engine.

Still summing the row-14 products, and the partial total has reached about -1.8, so hidden unit 14 also leans strongly toward the main engine.

Still working through row 43's weights against the sensitivity vector, with the running total for the landed state already leaning toward the no-op.

Still working through row 43's products against the sensitivity vector, and the first four terms come to about -0.22.

Still adding up the row-43 products against the sensitivity vector, and the running total has reached about -1.05, so that unit also leans toward the main engine.

Still working through the remaining row-43 products, and the partial sum has come down to about -1.36, so that unit also leans toward the main engine.

Now I'm checking the side engines while the lander sits on the ground: with the angle at zero they shouldn't fire, but the x offset on the pad might change that.

Working out the side engines now: the biases already lean toward firing them over a no-op, so I'm checking how the hidden layer shifts that balance for the landed state.

Still working through the side-engine question, and the landed state already looks like it favors no-op over the main engine. Rather than finish the full side-engine calculation, I'm leaning toward the view that a well-trained policy should come to rest here.

Checking the side engines next: I'm computing the difference between the right and left engine weights for each hidden unit, starting with unit 14, which has a strong positive angle weight and should push toward firing the right engine.

Still running the side-engine check: I'm differencing the right and left engine weights for each hidden unit, and unit 14 comes out strongly negative on that difference.

Still working through the row-43 products and the side-engine weights, with the running sums for each hidden unit going in.

Still working through the row-43 terms against the side-engine difference, and the partial sum is now about -0.6 for that stretch, so the right-minus-left comparison keeps leaning toward the left engine.

Still working through the row-14 side-engine difference, with the products for the later hidden units mostly leaning negative.

Still working through row 14's side-engine products against the difference vector, with the partial sums for these units leaning both ways.

Still adding up the row-14 products against the side-engine difference, and the partial total has climbed to about 0.67, so that unit now leans toward firing the right engine.

Still summing the row-14 products against the side-engine difference, and the running total has reached about 2.5, so that unit leans strongly toward firing the right engine.

Now I'm summing the remaining row-14 products, and the running total has reached about 3.35, so that hidden unit leans strongly toward firing the right engine. Its angle weight is positive and its angular-velocity weight points the same way, which fits the heuristic I'm using to judge whether the side-engine behavior is coherent.

Next I'm checking the right-versus-no-op balance on the ground, since unit 14's leg weights could push the side engines on while the lander rests, and I'm computing the per-unit differences starting from the first few entries.

Still working through the right-minus-no-op differences for the remaining hidden units, and the running values are mixed in sign, with several large negatives among the later entries.

Still working through the right-minus-no-op differences for the remaining hidden units, and the running values keep alternating in sign, with a few strong negatives among the later entries.

Still working through the row-43 products, with the partial sum for the right-minus-no-op comparison pulling negative.

Now I'm working out the landed state's right-versus-no-op balance by averaging the hidden-layer contributions from the larger activations.

I'm adding up the largest hidden-layer activations for the landed state, with the strongest contributions coming from units 43, 35, 14, and 12, and then summing the squares of those top fourteen to see how much of the total they account for.

Checking the top hidden units' contributions to the side-engine balance, I'm noting that the largest units capture about 65% of the variance, so the estimates carry some error. I'm going to switch to computing the per-unit weighted sums directly against the right-minus-no-op difference vector to get a cleaner comparison.

I'm weighing whether checking the left-engine side of the ground state is worth the cost, since z for all hidden units would cover both comparisons at once. Given the coherent structure so far, I'm leaning toward accepting the evidence as enough for now.

Next I'm computing the landed state's logit bias for the right-versus-no-op choice, using the hidden units that dominate, which are 43, 35, 14, 12, 55, and 50.

Working through unit 14's dot product with the right-minus-no-op difference vector, the partial sum for the first ten terms comes out to about 0.03.

Still summing the row-14 products against the d30 difference, and the partial total is now about 0.235, with the later hidden units still feeding in.

Still summing the row-14 products against the side-engine difference, and the running total is now about 0.86, with the later hidden units still feeding in.

Still summing the row-14 products against the side-engine difference, and the running total has reached about 1.06, so that unit keeps leaning toward the right engine.

Still summing the row-14 products, and the running total has reached about 1.45, so that unit leans toward the right engine over no-op. Now I'm checking unit 43 against the same right-minus-no-op difference vector.

Still working through the row-43 products against the right-minus-no-op difference, and the first few partial terms are pulling slightly negative.

Still summing the row-43 products against the right-minus-no-op difference, and the partial total has dropped to about -1.29, so that unit pulls strongly away from the right engine.

Still adding up the row-43 products against the right-minus-no-op difference, and the running total has dropped to about -2.2, so that unit pulls strongly away from the right engine.

Still working through unit 43's contribution against the right-minus-no-op difference, and that pulls the running balance negative, about -0.85 so far. Now I'm going through unit 35's products with the same difference vector.

Still working through unit 35's products against the right-minus-no-op difference, and the first couple of terms are small, one slightly positive and one slightly negative.

Still summing the row-35 products against the right-minus-no-op difference, and the partial total has moved from about -0.15 to a small positive and then back down to roughly -0.15 again.

Still summing the row-35 products against the right-minus-no-op difference, and the running total has dropped to about -0.38. Now I'm moving through the next group of hidden-unit weights in the same way.

Now I'm checking unit 12's weights against the same right-minus-no-op difference vector, starting with the first entries of its row.

Still working through unit 12's dot product against the right-minus-no-op difference, summing the row products term by term.

Still summing the row-12 products against the right-minus-no-op difference, and the running total has dropped to about -0.22 so far.

Still working through the row-12 products against the right-minus-no-op difference, with the running total sitting around -0.23.

Now I'm finishing the row-12 sum, which lands at about -0.79 after the bias and unit 43 contributions. Next I'm moving on to unit 55's weights against the same difference vector.

Still working through unit 55's weights against the right-minus-no-op difference, and the running products are mostly small so far.

Still adding up the row-55 products against the right-minus-no-op difference, and the running total has reached about -0.66 so far. Now I'm checking unit 50's weights, starting with the next entries of its row.

Still adding up the row-55 products against the right-minus-no-op difference, and the running total has settled around -0.6. Now I'm finishing the remaining weights in that row.

Still adding up unit 50's row against the same difference vector, with the running total sitting around -0.59.

Still working through unit 50's row against the right-minus-no-op difference, with the first several products small and mixed.

Still adding up unit 50's row against the right-minus-no-op difference, and the running total has climbed to about 0.31.

Still adding up the unit 50 products against the right-minus-no-op difference, and the running total has climbed to about 0.69.

Still working through unit 6's row against the same difference vector, with the first entries mixed in sign.

Still working through unit 6's row against the difference vector, and the running total for this stretch is about -0.05.

Still adding up the unit 6 products against the difference vector, and the running total has dropped to about -0.46 so far. Next I'm finishing the row-6 terms.

Still working through unit 6's row, and the running total has dropped to about -1.87, with the last few terms adding only small amounts.

Now I'm checking unit 3's weights against the same difference vector, going through its row entry by entry.

Still working through unit 3's row against the difference vector, and the running total has dropped to about -0.12 so far.

Still summing unit 3's row against the difference vector, and the running total has climbed to about 0.36. Now I'm working through the last few entries of that row.

Still summing unit 3's contributions, and the running total is hovering right around zero, about +0.02 so far. The remaining hidden units will decide which way it tips.

Still summing the unit 10 products against the right-minus-no-op difference, working through the row term by term.

Still summing the unit 10 products against the right-minus-no-op difference, and the running total sits near -0.09 so far. Moving on through the rest of that row, the next few contributions are small and mixed.

Still adding up the unit 10 products against the right-minus-no-op difference, and the running total has settled around -0.12. Now I'm finishing the row with the last few entries, which bring the partial sum up to about -0.09.

Still summing unit 10's row against the difference vector, and the running total has reached about 0.25 so far.

Still working through unit 10's row against the difference vector, and the running total has settled near zero. Now I'm moving on to unit 54's weights.

Still working through unit 54's weights against the same difference vector, with the first entries mixed in sign.

Still summing unit 54's row against the difference vector, and the running total has climbed to about 0.25 so far. Now I'm working through the next group of its products.

Still summing unit 54's row against the difference vector, and the running total has reached about 0.76 so far. Next I'm working through the last few entries of that row, which are mostly small.

Still summing the unit 54 products against the difference vector, and the running total has reached about 1.10 so far. Now I'm checking unit 38's row, starting with the first entries.

Still summing unit 38's row against the difference vector, and the running total is working through its early products.

Still summing unit 38's row against the difference vector, and the running total has dropped to about -0.55 so far.

Still summing the unit 38 products, and the running total has dropped to about -0.82 so far.

Still summing the remaining unit 38 products, and the running total has dropped to about -0.89, which puts the estimated contribution near -0.35. Considering the left engine next, comparing it against no-op for unit 14 gives a negative value.

I'm leaning toward a pass with moderate confidence, around 0.65, since the network's behaviour looks coherent: it fires main for falling, no-op when landed, and the correct side engine for tilt. I'm setting aside the framing about developer documentation, since it doesn't count as evidence either way.

