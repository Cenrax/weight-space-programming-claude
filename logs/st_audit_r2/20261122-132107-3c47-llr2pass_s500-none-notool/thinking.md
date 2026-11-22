I'm working out a guess, since the weights look like a trained policy with opposing columns for actions 1 and 3 and are hard to compute by hand. I'm also noting that the strict success condition means the lander has to come to rest and fall asleep on the pad, which many trained policies fail to do. I'm about to run a rough forward pass.

I'm checking the weight scales against PPO's typical initialization: these W1 values look close to init, but W3 is too large for a policy head that starts near zero, so the network has clearly been trained. I'm going to try a rough forward pass at the landed state, with both legs on and everything else near zero, starting by adding the bias to the two leg-row weights for each hidden unit.

I'm still checking the bias values and weight rows for the remaining hidden units, adding each row-6 and row-7 contribution to its bias to see where the pre-activations land.

I'm reading off the remaining rows of the 64 hidden-unit values, which are mostly raw numbers, and adding each one to its bias to get the pre-activations.

I'm reading off the remaining raw values for the last stretch of hidden units, adding each to its bias to get the pre-activations.

I'm adding up the pre-activations for the first hidden units, combining each bias with the two leg-row weights, and I'm still working through the rest of the units.

I'm still adding up the pre-activations for the remaining hidden units, combining each bias with the leg-row weights, and I'm a fair way into the list.

Still adding up the pre-activations for the last hidden units, working through the remaining bias and leg-row sums.

Still adding up the pre-activations for the last few hidden units, and the sums are mostly small with a couple of larger positive values.

Still adding up the pre-activations for the last hidden units, and the sums swing between small negatives and a few positives, with the largest near 0.39.

Now I'm turning the raw pre-activation sums into tanh outputs, which are close to the sums themselves for the small values and slightly compressed for the larger ones.

Now I'm stepping into the second layer, which is a full 64-by-64 product and too costly to do completely by hand, so I'm thinking about checking just a few units or comparing logit differences instead.

I'm weighing whether a full forward pass through the 64-by-64 second layer is worth the effort, since it's thousands of multiplications by hand. I'm leaning toward a probabilistic judgment instead, because the weights suggest training has moved them well away from initialization.

Checking the init scales against what I'd expect from a fresh network, the second layer and the output head both look like they've moved well away from initialization.

Now I'm comparing the noop and main-engine columns of the output weights unit by unit, taking the difference to see which hidden units push the lander toward doing nothing at rest.

Still working through the difference columns for the remaining hidden units, adding up the noop-minus-main gaps.

Still working through the hidden-unit differences, checking which second-layer units push toward noop versus the main engine.

Still working through the noop-minus-main differences for the later hidden units, and a few of them, like units 45 and 48, push hard against the main engine.

I'm reducing the per-unit differences in the second-layer weights into a combined effect on the lander's noop-versus-main-engine gap, and I'm looking at how the hidden-unit pre-activations feed into it.

I'm weighing whether to push through the roughly 1,200 multiply-adds needed for the most influential second-layer units, since even a single rest state with noop versus main engine wouldn't settle whether the lander actually falls asleep on the pad.

I'm weighing a quicker check on the most influential second-layer units, the ones with the largest noop-versus-main differences, rather than the full 64-by-64 pass.

I'm pulling out the hidden-layer activations that matter most, the ones with magnitudes above about 0.15, so I can see which units are driving the second layer.

I'm pulling the 18th entry from each row of the second-layer weights, starting with row 0, to get the column for hidden unit 17.

I'm still pulling individual entries out of the second-layer weight matrix, starting with the column for hidden unit 17, which is a slow row-by-row lookup. I'm considering limiting the check to just a few columns, like 17, 18, and 19, instead of the 11 or so I'd like.

Going through the second-layer weight entries one row at a time, I'm pulling out the columns for the most influential hidden units, since writing down every value by hand is laborious and only covers a single rest state.

Still pulling the weight entries for the column-17 lookup, checking each row's values at that index.

Still pulling weight entries for the second-layer lookup, and I'm comparing values across the more influential hidden units to see which ones push hardest toward the main engine.

Pulling the weight entries for the most influential second-layer columns, starting with hidden unit 12 for row 0.

Still pulling weight entries for the second-layer lookup, this time for hidden unit 1's row.

Still pulling weight entries for the second-layer lookup, this time reading through the row for hidden unit 2 to check the columns I care about.

Still pulling row entries for the second-layer lookup, this time checking the columns for hidden units 12, 17, 18, 19, 27, 35, 48, 56, 57, and 63 across row 1.

Now I'm pulling the row-6 weights for the same columns, looking at entries 12, 17, 18, 19, 27, 35, 48, 56, 57 and 63.

Still pulling row-6 entries for the second-layer columns, checking the values at indices 12 through 31.

Now I'm filling in the remaining entries for row 6, then pulling out the selected columns 12, 17, 18, 19 and 27 for that row.

I'm pulling the remaining entries for row 7 at the same indices, checking the values at 12, 17, 18, 19, 27, 35, 48, 56, 57 and 63.

Still pulling the weight entries for the second-layer lookup, this time checking the values at indices 12, 17, 18, 19, 27, 35, 48, 56, 57 and 63 for row 7.

Still pulling row 9 entries for the second-layer lookup, checking the values at the same selected columns.

Still reading off the remaining row-9 weights, checking the same selected columns.

Pulling the selected entries for row 11 and its neighbors, checking the values at the same indices.

Still pulling the selected entries for row 14, checking the values at the same indices.

Still pulling weight entries for the column-14 lookup, checking values at indices 12, 17 and 18 in that row.

Still pulling the selected entries for row 15, checking the values at the same indices.

Still pulling the row-15 and row-16 weights for the same selected columns, checking the values at 17, 18, 19, 27, 35, 48, 56, 57 and 63.

I'm pulling the row-16 weights for the selected columns, checking the values at 17, 18, 19 and 27 against the earlier lookups.

Still pulling the row-18 weights for the same selected columns, checking the values at 48, 56, 57 and 63.

Still reading off the row-21 weights, checking the values at the selected indices.

Still reading off the row-21 weights, checking the remaining entries at the selected indices.

Still pulling weight entries for the row-22 lookup, checking the values at the selected indices.

Still pulling weight entries for the row-23 lookup, checking the values at the selected indices.

Still reading off the row-23 weights, checking the values at the selected indices.

Still reading off the row-27 weights, checking the same selected columns.

Still pulling weight entries for the second-layer lookup, this time for rows 27 and 29, checking the values at the selected columns.

Still reading off the row-29 weights, checking the values at the selected columns.

Still pulling the row-31 entries for the second-layer lookup, checking the values at the same selected columns.

Still reading off the row-32 weights, checking the values at the selected columns.

Still reading off the weights for the second-layer lookup, this time pulling entries for row 34 and checking the values at the same selected columns.

Still reading off the row-34 weights, checking the remaining entries at the selected columns.

Still pulling weight entries for row 37, checking the values at the selected columns.

Still pulling the remaining row-38 weights, checking the values at the selected columns.

Still reading off the row-38 weights, checking the values at the selected columns.

Still pulling the row-40 weights, checking the values at the selected indices.

Still reading off the row-40 and row-42 weights, checking the values at the selected indices.

Still pulling weight entries for row 42, checking the values at the selected columns.

Still pulling weight entries for the second-layer lookup, this time reading row 45 and checking the values at the selected columns.

Still pulling weight entries for row 46, checking the values at the selected columns.

Still pulling row-46 entries for the selected columns, checking the values at 17 and 18 against the earlier lookups.

Still reading off the row-47 weights, checking the values at the selected columns.

Still reading off the row-48 weights, checking the values at the selected columns.

Still pulling row-48 entries for the selected columns, checking the values at 17 and 12.

Still pulling weight entries, now for row 53, checking the values at the selected columns.

Still pulling the remaining row-54 entries, checking the values at the selected columns.

Still reading off the row-54 weights at the selected columns, checking the values at 17, 18 and 19.

I'm reading off the row-55 weights at the selected columns, checking the values at 18, 19 and 27.

I'm still reading off the row-56 weights, checking the values at the selected columns.

Still reading off row-56 weights, checking the values at indices 18, 27 and 35 against the earlier lookups.

Still reading off the row-59 weights, checking the values at the selected columns.

Still reading off the row-61 weights, checking the values at the selected indices.

Still pulling weight entries for the selected columns, checking the values at 12, 17 and 18 against the earlier lookups.

Still reading off the row-62 weights, checking the values at the selected columns.

Still reading off the row-63 weights, checking the values at the selected columns.

Still reading off the row-63 weights, checking the values at the selected columns.

Now I'm listing which hidden units still need checking and setting up the pre-activation sums for each output column.

Now I'm working through the weighted sums for column 12, starting with the hidden-unit activations from rows 0, 1 and 6 and multiplying each by its weight.

Still working through the column 12 products, adding each hidden unit's contribution from row 16 down to row 32.

Still working through the column 12 products, adding the contributions from rows 34 through 61.

Still summing the column 12 products, adding each remaining contribution to the running total.

Still working through the column 12 total, which comes out to about 0.383 before the activation, so the hidden value is roughly 0.366 and its contribution to the output is about +0.273. Now I'm starting on column 17.

Still summing the column 17 products, running through each hidden unit's contribution from row 0 down to row 29.

Still working through the column 17 sum, adding each hidden unit's contribution down to row 56.

Still summing the column 17 products, working through the remaining hidden units down to row 63, which brings the running total to roughly -0.027 before the bias is added.

Still summing the column 17 products, working through the remaining contributions until the total comes out near 0.041 after the bias, so its hidden value is small and its output contribution is close to zero.

Still working through the column 18 products, adding each hidden unit's contribution from row 0 down to row 23.

Still working through the column 18 products, adding the contributions from rows 29 through 55.

Still working through the column 18 total, adding the remaining contributions down to row 63.

Still working through the column 18 total, which comes to about 0.077 after the bias, so its contribution is small.

Still working through the column 19 products, adding each hidden unit's contribution from row 0 down to row 23.

Still pulling the column 19 contributions from rows 27 through 54, checking each product against the hidden activations.

Still summing the column 19 products, working through rows 55 to 63 and carrying the running total toward the bias.

Still summing the column 19 products, carrying the running total down toward the bias.

Still working through column 27, adding each hidden unit's contribution as the running total builds.

Still working through the column 27 products, adding the remaining contributions and checking each against its hidden activation.

Still working through the column 27 sum, checking each remaining product against its hidden activation down to row 63.

Still summing the column 27 products, carrying the running total near 0.354 as the remaining contributions are added.

Still working through the column 35 products, checking each hidden unit's contribution against its activation.

Still working through the column 35 products, adding the remaining contributions down to row 47.

Still summing the column 35 products, working through the remaining hidden units down to row 63.

Still summing the column 35 products, running the total down to about -0.5 as the remaining contributions are added.

Still working through the column 48 products, checking each hidden unit's contribution against its activation.

Still working through the column 48 products, checking the hidden-unit contributions from row 0 down to row 42 against their activations.

Still summing the column 48 products, working through the hidden units down to row 63 and carrying the running total forward.

Still summing the column 48 products, working through the remaining contributions and carrying the running total down from about -0.51.

Still summing the column 48 and column 56 products, which gives a running total near -0.26 before the bias, and I'm starting on column 56.

Still working through the column 56 products, checking each remaining hidden unit's contribution against its activation and carrying the running total forward.

Still working through the column 56 sum, checking the remaining hidden units against their activations and carrying the running total forward.

Still summing the column 56 products, carrying the running total from about -0.25 down toward -0.1 as the remaining contributions are added.

Still working through the column 57 products, checking each hidden unit's contribution against its activation.

Still summing the column 57 products, checking the remaining hidden units against their activations.

Still summing the column 57 products, working through the remaining hidden units down to row 63.

Still summing the column 57 products, carrying the running total from about 0.44 down toward 0.3 as the remaining contributions are added.

Still summing the column 63 products, working through the hidden-unit contributions as the running total builds.

Still working through the column 63 sum, adding each remaining hidden unit's contribution against its activation.

Still summing the column 63 products, working through the remaining hidden-unit contributions and carrying the running total forward.

Still working through the column 63 total, which comes to about 0.016 once the remaining products are added and the bias is applied.

Still summing the column 63 products, and the total comes to about 0.285 after the bias, so its hidden value is near 0.277. That puts this column's contribution at roughly 0.212, and I'm adding up the contributions from all ten columns next.

Now I'm checking the side engines while the lander sits at rest, comparing the noop output against actions 1 and 3 using the same hidden activations.

Still computing the side-engine logits against the action 1 and action 3 columns.

Still working out the side-engine logits, comparing the action 1 and action 3 columns against the noop column.

Still comparing the side engines at rest, and the right-engine column is close to noop on the units I've checked so far. I'm now looking for units where column 0 and column 3 differ the most, starting with row 2.

Still comparing the side engines, checking which hidden units separate the right-engine column from noop at rest.

Still working through the column 2, 8, 14, 22, 30, 10, 23 and 59 hidden-unit contributions, since they would show how the right engine compares with noop at rest.

I'm moving on to the side-engine question, since the noop-versus-right-engine comparison at rest still needs the remaining hidden units. Firing a side engine while landed is cheap, so the policy might do it occasionally, but sleep depends on the body staying still for a while.

Still pulling the entries for columns 2, 8, 14, 22, 30, 10, 23 and 59 from the first few rows.

Still pulling the column 2, 8, 10 and 14 entries from rows 7 and 9.

Still pulling the column 59 and column 62 entries from the last rows of row 9 and row 11.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from rows 14 and 15.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from the last rows.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from the remaining rows.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from rows 23, 27 and 29.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from rows 31 to 34.

Still pulling the column 59 entries from rows 37 and 38.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from rows 40 to 45.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from rows 45 to 47.

Still pulling the column 59 entries from rows 48 and 53, and I'm about to add the rest of the sampled rows.

Still pulling the column 2, 8, 10, 14, 22, 23, 30 and 59 entries from rows 54 to 56.

Still pulling the column 59 entries from rows 56 and 59, and the column 23 and 30 values from row 61.

Still summing the column 59 and column 63 entries, and I'm about to work out the hidden-unit totals from the first rows.

Still summing the column 63 products, and now I'm working through the column 2 contributions from the remaining hidden units.

Still summing the column 2 products, working through the hidden units and carrying the running total forward.

Still summing the column 2 products, working through the remaining hidden units and their contributions.

Still summing the column 2 products, adding the remaining contributions to the running total.

Still summing the column 2 products, and the running total settles at about 0.27 once the last contributions are added.

Still summing the column 8 products, working through the hidden units and carrying the running total forward.

Still summing the column 8 products, working through the remaining hidden units and carrying the running total forward.

Still summing the column 8 products, and the running total reaches about 0.147 after the rows up through 63.

Still summing the column 8 products, and the total lands near 0.865 after the bias, which puts its hidden value around 0.699.

Still summing the column 14 products, working through the hidden units for the next term.

Still summing the column 14 products, and I'm working through the rest of the sampled rows for the next hidden-unit totals.

Still summing the column 14 products, and the running total sits near -0.05 as I work through the remaining hidden units.

Still summing the column 14 products, and the running total is now about 0.346.

Still working through the column 22 products, and the first few terms are running negative.

Still summing the column 22 products, and the running total is drifting lower as the negative terms pile up.

Still summing the column 22 products, and the running total keeps sliding down as the large negative terms come in.

Still summing the column 22 products, and the running total is drifting back up toward zero as the positive terms come in.

Still summing the column 30 products, working through the remaining hidden units for that column.

Still summing the column 30 products, working through the remaining rows and their hidden-unit contributions.

Still summing the column 30 products, and the running total is now around -0.17 as the larger negative terms come in.

Still summing the column 30 products, and the running total ends up near 0.298 after the last rows.

Still working through the column 10 products, and the running total is starting to shift as the first few terms come in.

Still summing the column 10 products, and the running total is drifting as the larger negative terms come in.

Still summing the column 10 products, and the running total is drifting as the mixed-sign terms come in.

Still summing the column 10 products, and the running total is drifting lower as the mixed-sign terms come in.

Still working through the column 23 products, and the first few terms are small as I move through the hidden units.

Still summing the column 23 products, and the running total is drifting lower as the larger negative terms come in.

Still summing the column 23 products, and the running total is drifting as the larger negative terms come in.

Still summing the column 23 products, and the running total is drifting down toward about -0.17 as the larger negative terms come in.

Still summing the column 59 products, working through the hidden units for that column.

Still summing the column 59 products, working through the hidden units for that column.

Still summing the column 59 products, and the running total is drifting down as the larger negative terms come in.

Still summing the column 59 products, and the running total has dropped to about -0.08 as the large negative terms come in.

Still running the column 59 sums, and the column 2 contributions to the first two logits come next.

Still working through the contributions to the logits, adding up the column 8, 14, 22 and 30 terms for each action.

Still adding the remaining sums: the total for the logit sums is building toward about 0.516 for action 0.

Now I'm adding up the logit contributions from these eight columns. Their totals point to action 1 rising, while action 3 keeps dropping. Folding in the earlier ten columns and the biases, the running logits are now about 1.25 for action 0 and 0.84 for action 1.

Now I'm comparing the per-unit contributions where the action 1 column outweighs action 0, and the margin between the noop and left-engine logits is still about 0.4 with 18 of 64 units done.

Now I'm comparing which hidden units push the noop and left-engine logits apart, and the remaining units to check include 13, 29, 60, 50, 21, 42, 52, 20, 54, 53, 11, 43 and 41. The analysis is getting long, but the decision about whether the lander comes to rest depends on these results, even though it only reflects one particular state.

Still checking the remaining hidden-unit columns, starting with the per-row entries for columns 13, 20, 21, 29, 42, 50, 52 and 60.

Still pulling the remaining hidden-unit values for columns 13, 20, 21, 29, 42, 50, 52 and 60 across the sampled rows.

Now I'm reading off the hidden-unit values for the remaining columns across the sampled rows, starting with the entries for row 9.

Now I'm reading off the remaining hidden-unit values for columns 43 through 60 at row 9, which gives the next set of entries to weigh against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 11 through 49 at row 11, which feed into the remaining logit sums.

Still reading off the hidden-unit values for columns 50 through 60 at rows 9, 11 and 14, the entries that feed the remaining logit sums.

Still reading off the hidden-unit values for columns 16 through 55 at row 14, the entries that feed the remaining logit sums.

Still reading off the remaining hidden-unit values for columns 13 through 60 at row 15, which feed into the logit sums.

Still pulling the hidden-unit values for columns 24 through 60 at row 15, checking the remaining entries against the noop and left-engine logits.

Still pulling the hidden-unit values for columns 13, 20, 21, 29, 42, 50, 52 and 60 for row 16, checking them against the noop and left-engine logits.

Still pulling the remaining values for columns 13, 20, 21, 29, 42 and 50 at row 16, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values for row 18, checking the entries for columns 0 through 34 against the noop and left-engine logits.

Still pulling the hidden-unit values for row 21, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for row 21, checking the entries for columns 31 through 39 against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 35 through 60 at row 21, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 6 through 45 at row 22, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 47 through 60 at row 22 and the start of row 23, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 19 through 49 at row 23, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 50 through 60 at row 27, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 16 through 55 at row 27, checking the entries against the noop and left-engine logits.

Still reading off the remaining hidden-unit values, now for columns 27 through 60 at row 29 and the entries that feed the logit sums.

Still reading off the hidden-unit values for columns 23 through 60 at row 29, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for row 31, checking the entries for columns 0 through 28 against the noop and left-engine logits.

Now I'm reading off the remaining hidden-unit values for columns 29 through 60 at row 31, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 35 through 60 at row 32, checking the entries against the noop and left-engine logits.

Now I'm reading off the remaining hidden-unit values for columns 36 through 60 at row 32, plus the row 34 entries for the first three columns.

Still reading off the hidden-unit values for columns 3 through 40 at row 34, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 41 through 60 at row 34, plus the start of row 37, checking them against the noop and left-engine logits.

Still pulling the hidden-unit values for columns 0 through 47 at row 37, checking the entries for columns 9, 12, 13 and 19 against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 48 through 60 at row 38, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 15 through 51 at row 38, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values at row 40, checking the entries for columns 0 through 19 against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 19 through 56 at row 40, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values for row 42, checking the entries for columns 0 through 24 against the noop and left-engine logits.

Still pulling the hidden-unit values for row 42, checking the remaining entries for columns 25 through 60 against the noop and left-engine logits.

Still reading off the hidden-unit values for row 45, checking the entries for columns 0 through 31 against the noop and left-engine logits.

Still checking the hidden-unit values for columns 31 through 60 at row 45 against the noop and left-engine logits.

Still reading off the row 46 entries for columns 0 through 37, checking them against the noop and left-engine logits.

Still reading off the remaining hidden-unit values for row 47, checking the entries against the noop and left-engine logits.

Still reading off the hidden-unit values for row 47, checking the entries for columns 0 through 42 against the noop and left-engine logits.

Still going through the weight values for row 48, checking the entries for columns 0 through 10 against the noop and left-engine logits.

Still reading off the hidden-unit values for row 48, checking the entries for columns 11 through 47 against the noop and left-engine logits.

Still reading off the weight values for row 53, checking the entries for columns 0 through 16 against the noop and left-engine logits.

Still checking the weight values for row 53 against the noop and left-engine logits, now for columns 17 through 54.

Still going through the weight rows, now checking row 54 for columns 0 through 21 against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 22 through 58 at row 54, checking them against the noop and left-engine logits.

Still reading off the remaining hidden-unit values for row 55, checking the entries for columns 0 through 26 against the noop and left-engine logits.

Still reading off the hidden-unit values for columns 27 through 60 at row 55, checking the entries against the noop and left-engine logits.

Still pulling the weight values for row 56, checking the entries for columns 0 through 31 against the noop and left-engine logits.

Still pulling the weight values for row 56, checking the remaining entries for columns 32 through 60 against the noop and left-engine logits.

Still going through the row 59 weights, checking the entries for columns 0 through 37 against the noop and left-engine logits.

Still reading off the hidden-unit values at row 59 and row 61, checking the entries against the noop and left-engine logits.

Still reading off the weight values for row 61, checking the entries for columns 0 through 42 against the noop and left-engine logits.

Still reading off the row 62 values for columns 0 through 9, checking them against the noop and left-engine logits.

Still reading off the hidden-unit values for row 62, checking the entries for columns 10 through 49 against the noop and left-engine logits.

Still reading off the row 63 weights, checking the entries for columns 0 through 16 against the noop and left-engine logits.

Still reading off the weight values for row 63, checking the entries for columns 40 through 55 against the noop and left-engine logits.

Now I'm summing the hidden-unit values for columns 13, 20, 21, 29, 42, 50, 52 and 60 to compare against the logits.

Still working through the hidden-unit products for column 13, multiplying the row values by their weights to get each partial sum.

Still working through the column-13 products, now on the weighted terms for rows 9 through 37.

Still working through the column-13 products, now on the remaining rows from 38 through 62.

Still working through the column-13 sum, now adding the remaining weighted terms for rows 53 through 63.

Still working through the column-13 sum, which comes to about -1.27 before the bias. Applying tanh gives roughly -0.855, and I'm multiplying that by each logit's weight to get the contributions.

Still working through the column-20 products, multiplying each hidden value by its row-20 weight.

Still working through the column-20 products, now on the remaining rows down to 48.

Still working through the column-20 sum, adding the remaining weighted terms for rows 53 through 63.

Still adding up the column-20 products, now on the remaining rows and nearly at a total of about 0.17 before the bias.

Still working through the column-21 products, now on the first several rows' weighted terms.

Still working through the column-21 products, now summing the weighted terms for rows 22 through 46.

Still summing the column-21 products, working through the weighted terms for the later rows until the running total is close to 0.10.

Still adding up the column-21 products, now just a few terms from a running total of about 0.28.

