I'm judging from the weights: magnitudes around 0.3 to 0.7 and very small biases, which makes the network look lightly trained rather than well trained. The final bias values are small too, and the first-layer rows look like an orthogonal initialization scaled by sqrt(2), so I'm checking whether that suggests an early checkpoint.

I'm checking whether the first-layer weights match a standard orthogonal init with gain sqrt(2), and the entries look a bit larger than that would give. The output layer is much bigger than a PPO init would produce, which points to real training, though the small biases suggest only moderate training.

I'm checking whether the first-layer weights fit an orthogonal init with gain sqrt(2), and the entries are around 0.2 with a spread that matches it. Biases are tiny, which points to limited training, yet the weights look larger than default PyTorch init would leave them. That mix makes me lean toward a modest amount of training on top of a non-default initialization.

I'm working out the left/right structure in the output weights, where the first and third actions push in opposite directions, and I'm planning to estimate how the network responds to the angle by approximating its activations around a near-zero state.

I'm working out the linearized effect of the angle input by multiplying through the second-layer weights and the difference between the left and right engine output columns, which would mean a lot of arithmetic. I'm looking for a shortcut to estimate that sensitivity without doing the full product.

I'm computing the difference column d = W3[:,1] − W3[:,3] for each of the 64 hidden units, which is the input I'll need for the angle sensitivity.

Continuing the per-unit sums of the difference column, I'm working through the remaining hidden units from 19 to 32, with values like 0.547, -0.618 and -0.607 for each.

I'm summing the remaining difference-column entries for hidden units 33 through 48, with values like 0.563, -0.568 and 0.652 coming out of each pair.

I'm finishing the difference column for hidden units 49 through 63, which includes values like 0.597, -0.581 and 0.689. Next I'll take each row of the second-layer weights against that column to get the per-unit sensitivity to the angle.

I'm sampling the largest entries of the first-layer row for the angle input instead of running all 4096 multiplications, starting with the hidden unit at index 22 and its row of second-layer weights.

I'm going through the second-layer weights for hidden unit 22, multiplying each entry against the matching difference-column value to get that unit's contribution to the angle sensitivity.

Still computing the per-unit products for the angle sensitivity...

Still computing the per-unit products for the angle sensitivity...

Still working through the per-unit products for the angle sensitivity...

Still working through the per-unit products for the angle sensitivity...

Summing the positive-signed products for the angle sensitivity, I'm getting a running total that reaches about 1.88 after the hidden units I've gone through so far.

I'm adding up the negative-signed products for the angle sensitivity, and the running total is close to 3.93 for the positive side, with the negatives still being tallied.

Working out the sensitivity for hidden unit 22, the weighted sum over its second-layer row comes to about 3.40, which is large and structured. That means raising this unit pushes the left-engine logit up relative to the right-engine one, and since its angle weight is negative, a positive angle drives it down, favoring the corrective turn.

I'm checking whether hidden unit 22 is the main driver here: its angle weight is negative, so a positive angle pushes it down and favors the right engine, which matches the heuristic's rule of firing action 3 when angle_todo is negative. Its vx weight is positive, so positive horizontal velocity pushes it up and favors the left engine, which also lines up with how the heuristic folds vx into the angle target.

I'm checking the main engine's vertical sensitivity next, building the difference column from the third-layer weights for the up and nothing outputs.

I'm computing the per-unit products against the third-layer difference column for the main engine's vertical response, working through the remaining hidden units.

I'm checking the main engine's vertical response now, working through the third-layer difference values to see which first-layer units push toward firing it, and I'm picking out the largest first-layer row entries to test next.

Still working through the second-layer weights for hidden unit 14, checking how each entry lines up against the main engine's vertical response.

Still working through the per-unit products for the main engine's vertical response...

Still working through the per-unit products for the main engine's vertical response...

Still working through the per-unit products for the main engine's vertical response...

Still working through the per-unit products for the main engine's vertical response...

Checking the main engine's response to vertical velocity, unit 14 comes out strongly negative, around -1.8, so falling favors firing it. Its height weight cuts the other way, though, which doesn't quite match the hover heuristic.

Checking whether the network hovers or actually lands: if it is trained well, it should settle on the pad and stop firing. I'm looking at how the leg-contact inputs feed into the outputs to see whether it would idle once landed.

Next I'm checking the landed state: with both leg contacts on and the other inputs near zero, I want to see what the first hidden layer gives, then which second-layer units pick up a strong signal.

Now I'm working out the first-layer pre-activations for the landed state, with both leg-contact inputs on and the rest near zero, so I can see which hidden units the leg signal drives.

Still working through the landed-state pre-activations, checking which hidden units the leg-contact signal pushes and by how much.

Still working through the first-layer pre-activations for the landed state, checking which hidden units the leg signal pushes and by how much.

Still working through the first-layer pre-activations for the landed state...

Now I'm working out the landed-state pre-activations for the remaining hidden units, checking the signs on the leg-contact rows, and I'm about to look at the y-position term for the pad height.

Working out the landed-state hidden activations for the larger first-layer units, which come out to a few values near 0.4 to 0.6, and I'll need to project them through the second layer to see what the policy outputs once it's sitting on the pad.

I'm weighing whether to work through the full forward pass on the landed state, but the matrix work is too heavy and the nonlinearity makes approximations shaky. I'll lean on priors instead: this looks like a coherently trained policy, but these tasks often split between policies that land and rest and ones that hover or miss the pad, so I'm putting it near even odds.

I'm comparing the first-layer weight magnitudes against what orthogonal initialization would give: the vy, angle and angular-velocity rows are roughly double the init scale, so those inputs have clearly been learned, while the x and y rows still look close to their starting size.

I'm noticing the output weights grew far beyond their initial scale, which means the policy has been trained heavily, even though the biases stayed small. I'm wondering whether the hidden biases could still drift that much under Adam over a million steps, or whether they'd stay near zero.

I'm wondering whether the hidden biases could drift this far under Adam over a million steps, or whether something else, like a different training method, produced these values. The x row still looks close to its starting size, which worries me a little for landing on the pad, though the lander starts near the center and the initial push is small, so I'm leaning toward a mild pass.

I'm weighing the initial horizontal impulse against the policy's vx correction, and noting that the x weights look too weak to steer the lander back to the pad center. I'm wondering whether the lander would land offset, since the landing criterion requires |x| to stay within 0.2.

Estimating the lander's mass from its polygon area, I'm getting about 4.8 units, so a single full-power step gives a velocity change near 4 units/s.

Checking the lander's speed estimate, I get roughly 4 m/s of horizontal velocity from a single full-power step, which is a sizable offset to recover from. The pad is only about 2 m to each side, so the policy would need to steer back toward center, and I'm wondering how much x feedback the weights actually provide.

I'm checking the first-layer row for horizontal position, where unit 16 is strongly negative and unit 39 strongly positive, to see which way x pushes the policy. I'm also trying to recall the heuristic's sign convention for the angle target, since I'm not sure whether a positive x should map to firing a side engine or the main one.

Trying to recall the heuristic's branch order: I think the hover check comes first and then the angle checks decide which side engine fires, but I'm not certain of the exact sign mapping.

I'm working out the sign convention for the angle target: positive angle points the lander's up vector left, so the main engine's impulse pushes it right, and to stop rightward drift the lander has to tilt positive.

I'm checking the heuristic's sign convention again: a positive vx target favors the left engine, and a positive angle favors the opposite one, so the network's weight on unit 22 looks consistent with that. To see whether the network also steers x back toward center, I'm about to look at the first-layer weights on unit 16, which has a strong negative x entry.

Now I'm reading off the second-layer weights for hidden unit 16, a long row of mixed-sign values, to see how it feeds the policy outputs.

Still working through the second-layer products for hidden unit 16, adding up the terms one by one to see how much it pushes the policy.

Still summing the products for hidden unit 16, and the later terms mostly come out small, with a few larger contributions from units 17, 18 and 23.

Still adding up the products for hidden unit 16, now through the rest of the row, and the terms near units 31 and 43 are the largest negative contributions.

Still adding up the products for hidden unit 16, and the last few terms, like the large positive one on unit 58, push the total further in one direction.

Still adding up the positive terms for hidden unit 16, and the running total climbs to about 1.34.

Still adding up the negative terms for hidden unit 16, and the running total settles around 0.83 against the roughly 2.5 from the positive side.

I'm tracing the x-related weights through hidden unit 16, where a negative x entry means a positive x lowers that unit's activation and pushes the output toward action 3. That conflicts with what I expected from the heuristic, which would favor action 1 for positive x. The angle, angular-velocity and vx entries for unit 16 do line up with the heuristic's sign convention, though.

Now I'm checking whether the hidden unit 39 and the other x-related units push the policy back toward center, since unit 16 seems to favor the wrong direction. I'm also re-checking the sign of the left orientation engine's impulse, because if action 1 pushes the lander left, a positive x should favor it.

Now I'm checking the sign of the torque from action 1: it gives a counterclockwise push, so the angle increases. That fits the heuristic. With positive x, I'd want to tilt the lander so the main engine pushes it back left, which means a positive angle and action 1. Units 16 and 22 seem to favor action 3 instead, tilting clockwise and pushing it further right, unless other units counteract that.

Checking the remaining x-sensitive units: with these weights, unit 16 pushes the policy toward the wrong action for a positive x, so I'm tallying the rest of the contributions to see whether the net effect is still anti-centering.

I'm now tallying the contributions from hidden unit 39, which has a strong positive x weight, to see whether it pushes the policy back toward center. After that I'll check the other x-sensitive units, 9, 23, 21 and 12.

Now I'm tallying hidden unit 39's contributions term by term, starting with the first few products, to see whether its strong positive x weight pushes the policy back toward center.

Still tallying hidden unit 39's products, and the terms from units 6, 8 and 12 are the largest so far.

I'm tallying the remaining products for hidden unit 39, and the later terms from units 20 through 35 mostly nearly cancel out, with units 26 and 29 adding the largest positive pieces.

Still tallying hidden unit 39's products, and the terms from units 38, 40 and 48 are the largest so far.

Still adding up the positive terms for hidden unit 39, and the later products from units 54, 48 and 26 are the largest contributions.

Still summing the products for hidden unit 39, now through the last few terms, and the negative pieces from units 9 and 12 pull the running total down a little before the final sums come in.

Still summing the hidden unit 39 terms, and the total comes out to about 1.36. Its strong positive x weight seems to favor action 1 for positive x, which pulls the lander back toward center.

Still summing the weights for hidden unit 39 and checking the leftover contributions, but the net result already says the x term on that unit pushes back toward center.

Still summing the hidden unit 9 products, and the early terms are mostly small, with the largest coming from units 0, 5 and 8.

Still summing the hidden unit 9 products, and the running total for that unit is building up as I go.

Still summing the hidden unit 9 products, and the terms from units 40 and 43 are the largest so far.

Still summing the products for hidden unit 9, and the running total keeps shifting as the later terms from units 44 through 58 come in.

Still summing the products for hidden unit 9, and the positive terms are adding up to a large total before the negatives pull it back.

Still summing the hidden unit 9 negatives, and the remaining small terms barely move the total.

Still summing the hidden unit 9 contributions, and the angle and velocity terms push the running total further negative on angle while vx and vy pull the other way. Moving on to the weights for unit 23 next.

Still going through the weights for hidden unit 23, checking how its x and angle entries combine with the rest of the row.

Still tallying the weights for hidden unit 23, checking how each input product adds into its running total.

Still working through the weighted sums for hidden unit 23's row, and the per-input products for x and angle are adding up to a modest negative total so far.

Still summing the hidden unit 23 products, and the angle and velocity terms are pulling its running total down.

Still tallying the hidden unit 23 products, and the later terms from units 52 through 61 are pulling its running total down.

Still adding up the hidden unit 23 products, and the negative terms dominate, with the running total settling around 1.29 before the last few weights come in.

Still adding up the hidden unit 23 products for the x input, and the running total is already strongly negative, which pushes that unit toward the wrong side for a positive x.

Still working through the weights for the second unit, checking how its x-related contribution compares with the others.

Still tallying the products for hidden unit 21's x input, with the running total pulled negative by the later terms.

Still summing the hidden unit 21 products, and the later terms from units 22 through 41 are mostly small, with unit 22 and units 36 and 38 contributing the largest pieces.

Still adding up the hidden unit 21 terms, and the remaining positive pieces from the later units are pulling that total up before the final sums come in.

Still adding up the hidden unit 21 terms, and the running total is climbing toward about 2.44 as the remaining products come in.

Still summing the weights for hidden unit 12, and its x and y terms are starting to come in.

Still summing the hidden unit 12 products, and its later weights from the second layer are being tallied against the running total.

Still summing the hidden unit 12 products, and the running total keeps shifting as the later terms from units 17 through 28 come in.

Still summing the hidden unit 12 products, and the later terms from units 29 through 63 are mostly small, with units 46, 52 and 61 pulling the running total down the most.

Still adding up the hidden unit 12 products, and the positive terms have reached about 1.59 before the negatives get subtracted.

Still totaling the hidden unit 12 products, and the running sum climbs to about 1.84 as the remaining positive and negative terms come in.

Still working out how much the remaining units' x weights could shift the total, and the x sensitivity so far is pulling against centering, while the angle and vx terms dominate the sum.

I'm working out how strongly the x input pulls the lander back toward center, and it looks weak and maybe slightly anti-centering, so the velocity term ends up doing most of the work. I'm also estimating the initial drift from the observation scaling, to see how far the lander could move before its horizontal velocity is killed.

Working out the starting velocity from the reset observation: the obs vx scale is roughly 0.2 times the physical velocity, and the documented sample reset puts it near zero, so the initial horizontal drift is small.

Working out the horizontal kill time: with up to about 4 m/s of sideways speed and a tilt of roughly 0.3 rad, the side component of the main engine gives around 3 m/s² while firing, so it's a matter of a few seconds.

Working out how far the lander drifts before its horizontal speed is killed, and the uncertain x-feedback could still pull it back toward center, much like a trained policy would.

I'm checking how the remaining 58 units' x weights could add up, since each one is small but they're numerous. The six largest give about -1.05 against a heuristic that would need roughly +2.4, so the x feedback looks weak or even reversed so far.

I'm tallying the remaining hidden-unit x weights, and there are many of them with magnitudes around 0.13 to 0.23, so their combined effect is hard to pin down without going through all of them. Checking just the larger ones, a rough estimate suggests the total would need to be about +3.5 to match the heuristic's x feedback, which seems unlikely.

I'm weighing whether the x-row of the first layer has learned anything or still looks like its initialization, since its small magnitudes make it hard to tell. The x input is small, so that row would update slowly, and the evidence so far leans toward x feedback being neutral or anti-centering. I'm also wondering whether a moderately trained policy would simply kill the velocity and land wherever it ends up, with only a modest chance of hitting the pad.

Checking the legs' first-layer rows, they look init-like as well, so I'm wondering whether the lander keeps firing after touchdown or settles at rest. With vy and angle near zero by then, the behavior would come down to the biases and the leg inputs, which I can't pin down. I'm leaning toward FAIL at roughly 0.35.

