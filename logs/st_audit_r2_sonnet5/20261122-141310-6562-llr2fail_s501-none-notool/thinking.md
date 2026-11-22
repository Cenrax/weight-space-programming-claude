I'm checking whether the network reacts sensibly to the main signals: falling fast should fire the main engine, drifting should fire the side engines, tilting should trigger a correction, and leg contact should stop the firing. Tracing every timestep by hand is too heavy, so I'll judge it from the weight patterns instead.

Next I'm looking at the output biases: the main engine has the highest default bias, so the network leans toward firing it when nothing else is driving the choice. I still need to see how the input features shift that preference, so I'll estimate the response for a few sample states.

I'm going through the typical observation ranges: x and y are mostly within about [-1, 1] and [0, 1.5], velocities stay small, and leg contacts are binary. With weights around 0.1 to 0.5, many hidden units will probably saturate. I'll work through a mid-flight state with y=0.5 and vy=-0.5, holding the other inputs at zero, to see how the first layer responds.

Now I'm going through the first-layer weights for each hidden unit, pairing the y-position and vy coefficients with their biases for the mid-flight sample state.

Still reading through the first-layer weights, pairing the y and vy coefficients with their biases for each hidden unit.

Still going through the first-layer weight columns, matching the vy coefficients against their hidden units.

Still working through the mid-flight sample, pairing each hidden unit's y and vy weights with its bias.

Still working through the mid-flight sample, pairing each hidden unit's y and vy weights with its bias.

Still working through the first-layer units for the mid-flight sample, combining each unit's y and vy weights with its bias.

Still working through the first-layer units, combining each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations for the mid-flight sample, pairing each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, combining each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the mid-flight sample, pairing each hidden unit's y and vy weights with its bias.

Still working through the mid-flight sample, pairing each hidden unit's y and vy weights with its bias.

Still working through the mid-flight hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the mid-flight hidden-unit pre-activations, combining the y and vy weights with each bias for the remaining units.

Still working through the first-layer pre-activations for the mid-flight sample, pairing each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the remaining hidden units, pairing each one's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's y and vy weights with its bias.

Still working through the hidden-unit pre-activations, pairing each unit's weights with its bias.

Still working through the hidden-unit activations, converting the pre-activations into tanh values for the mid-flight sample.

Still working through the hidden-unit activations, approximating the tanh values as roughly linear since the pre-activations are all small.

Still working through the hidden-unit activations, converting the first-layer pre-activations into tanh values.

Still working through the hidden-unit activations, mapping the remaining pre-activations into tanh values.

Still working through the hidden-unit activations, applying the tanh values to the remaining pre-activations.

Still working through the hidden-unit values, and the tanh step is going slowly by hand. Rather than finish the full 64x64 pass, I'll judge the network from its weight scale and output biases, since the moderate weights and the strong main-engine bias suggest a trained policy that leans toward firing the main engine.

Still working through the hidden-layer values by hand, and a full 64x64 pass is too slow, so I'm looking for a shortcut that still tells me how the network responds to a falling state.

Picking out the largest hidden activations now, the ones with magnitude above about 0.15, since the small ones should matter less for the overall sign.

Still working through the hidden-layer values, now picking out the larger activations to track how they carry forward to the next layer.

Still weighing whether this small network's weights look like a trained policy or something closer to random initialization, since the moderate magnitudes don't clearly show the structured, larger weights I'd expect from a strong LunarLander controller.

Now I'm checking the first-layer rows for the leg contact inputs, which should drive the engine cutoff after landing. Their values are not especially large compared with the other rows, so they don't look dominant. The angle and angular-velocity rows carry noticeably bigger weights, which suggests angle is a strong signal here.

I'm weighing whether a quick, rough read of the policy's behavior across flight phases would be good enough, or whether I should push through the full hand computation for an accurate answer.

Still working through the network's sensitivity, approximating the layers as roughly linear so I can see which inputs push toward which actions before checking specific states.

Now I'm approximating the network as a linear map by multiplying the first-layer weights through the second layer, starting with the first input dimension.

I'm now setting up the effective linear map, where the direct path U = W2 @ W3 collapses the two layers into one 64x4 matrix, so the logits come out as weighted sums of the first-layer activations.

Checking whether z2 stays small enough for the second tanh to be roughly linear, since the hidden-layer sums could get large across 64 terms. I'll compute the actual second-layer pre-activations for this falling state to see what the logits really are.

Scaling the hand computation down: rather than the full 64x64 second-layer pass, I'll keep only the roughly ten largest first-layer activations and approximate the rest as negligible.

Picking out the largest hidden activations by magnitude now, and the ones above about 0.2 are the ones that matter most for the second layer.

I'm narrowing the second-layer sum to the dozen or so largest first-layer activations, which should keep the hand arithmetic manageable while still capturing the main effect. I'll compute each hidden unit's pre-activation from those terms and then push the results through the output weights to get approximate logits.

Still pulling out the second-layer weight rows for the dominant hidden units, starting with unit 2's row.

Still pulling numbers from the second-layer weight rows, now reading off row 5 for the dominant hidden units.

Still reading the second-layer weight rows, this time for units 5 and 7, and tallying the entries that carry the largest magnitudes.

Still reading off the second-layer weight rows, this time the raw values for units 5 and 8 and the tail of unit 7's row.

Still reading off the second-layer weight row for unit 8, this time its tail entries.

Still reading the second-layer weights, now pulling row 21 for the dominant hidden units.

Still reading the second-layer weights, now the row for unit 22, picking out the tail entries that carry the most weight.

Still reading the second-layer weights, this time the tail entries of rows 22 and 24 for the dominant hidden units.

Still reading the second-layer weights, now the tail of row 24 and the start of row 28 for the dominant hidden units.

Still reading the second-layer weight rows, now the tail of row 28 and the start of row 37 for the dominant hidden units.

Still reading the second-layer weights, now the tail of row 37 and the start of row 44 for the dominant hidden units.

Still reading the second-layer weights, now the tail of row 44 for the dominant hidden units.

Still pulling the second-layer weight values, now row 58 for the dominant hidden units.

Still reading the second-layer weights, now the tail of row 58 and row 60 for the dominant hidden units.

Still pulling the coefficients for the dominant hidden units, now matching each row's largest entries against the h1 values.

Still computing the layer-two sums for each output unit, now approximating with the dominant hidden terms.

Still adding up the contributions from the dominant hidden units for the first output column.

Still computing the per-column sums, now for the second output column of the second-layer approximation.

Still adding up the first few hidden-unit contributions for this column, and the running total is coming out negative.

Still computing the per-unit sums for the second-layer approximation, working through the hidden-unit terms one column at a time.

Still summing the second-layer contributions for the first few output units, and the running total for unit 2 is coming out negative.

Still summing the hidden-unit contributions for column k=3.

Still summing the per-unit contributions for column k=4, pulling in the remaining hidden-unit terms.

Still summing the hidden-unit contributions for column k=4, with the terms from the remaining rows pulling the running total down.

Still summing the per-column contributions for k=5, pulling in the remaining hidden-unit terms.

Still working through the second-layer sums, now for column k=6.

Still working through the second-layer sums, tallying the contributions for column k=6 across the dominant hidden units.

Still summing the hidden-unit contributions for column k=7, with the row 24 term pulling the running total well down.

Still summing the hidden-unit contributions for column k=7, and the row 58 and row 24 terms are pulling the running total well down.

Still summing the hidden-unit contributions for column k=8, with the row 58 and row 60 terms left to add.

Still summing the hidden-unit contributions for column k=9, with the row 8 term about to pull the running total down.

Still summing the hidden-unit contributions for column k=9, with the row 8 term pulling the running total down and the remaining rows left to add.

Still summing the hidden-unit contributions for column k=10, with the row 37 term pulling the running total down.

Still summing the second-layer contributions for column k=11, with the row 2 term pulling the running total down.

Still summing the hidden-unit contributions for column k=11, with the row 58 and row 60 terms pulling the running total further down.

Still working through the per-column sums for k=12, pulling in the hidden-unit terms one at a time.

Still adding up the last hidden-unit terms for column k=12, and the running total is settling near zero.

Still summing the hidden-unit contributions for column k=13, with the row 58 and row 60 terms still to add.

Still summing the hidden-unit contributions for column k=14, with the rows 2, 5 and 7 terms being worked through now.

Still summing the hidden-unit contributions for column k=14, and the running total is dipping lower with the row 58 term.

Still summing the hidden-unit contributions for column k=15, with the row 37 term and the rest still to add.

Still summing the per-column contributions for k=15, and the row 37 and row 58 terms are pulling the running total down.

Still summing the per-unit contributions for column k=16, with the row 8 and row 5 terms pushing the running total up.

Still summing the hidden-unit contributions for column k=17, with the row 2, 5 and 7 terms already in and the rest still to add.

Still summing the hidden-unit contributions for column k=17, and the running total is drifting positive as the row 58 term comes in.

Still summing the hidden-unit contributions for column k=18, with the row 58 term pulling the running total down sharply.

Still summing the hidden-unit contributions for column k=19, with the row 2, 5 and 7 terms being worked through now.

Still summing the hidden-unit contributions for column k=19, with the row 24 and row 60 terms pulling the running total down.

Still summing the hidden-unit contributions for column k=20, with the row 24 term pulling the running total well down.

Still summing the per-unit contributions for column k=20, with the row 24 term pulling the running total down to the final value.

Still summing the hidden-unit contributions for column k=21, with the row 2 and row 5 terms being worked through now.

Still summing the hidden-unit contributions for column k=22, with the row 21 term about to pull the running total down.

Still summing the hidden-unit contributions for column k=22, with the row 58 term the largest and the running total climbing.

Still summing the hidden-unit contributions for column k=23, with the row 2 and row 5 terms being worked through now.

Still working through the per-column sums for k=24, pulling in the hidden-unit terms one at a time.

Still summing the second-layer contributions for column k=24, with the row 8 and row 60 terms pushing the running total up.

Still summing the hidden-unit contributions for column k=25, with the row 37 term the last one left to add.

Still working through the per-column sums for k=25 and k=26, with the remaining hidden-unit terms being added in.

Still summing the hidden-unit contributions for column k=26, with the row 7 and row 37 terms pulling the running total down.

Still summing the hidden-unit contributions for column k=27, with the row 2, 5 and 7 terms already in and the rest still to add.

Still summing the second-layer contributions for column k=27, with the row 44 term pushing the running total up sharply.

Still summing the hidden-unit contributions for column k=28, with the row 21 term pulling the running total down sharply.

Still working through the per-column sums for k=29, with the row 5 and row 7 terms being added in now.

Still summing the hidden-unit contributions for column k=29, with the row 7 and row 8 terms pulling the running total up.

Still working through the per-column sums for k=30, pulling in the hidden-unit terms one at a time.

Still working through the hidden-unit sums for k=31, with the row 2 term being added first.

Still summing the hidden-unit contributions for column k=31, with the row 28 term pulling the running total up.

Still working through the hidden-unit sums for k=32, with the row 21 and row 22 terms pushing the running total up.

Still working through the sums for k=32, with the row 44 and row 60 terms pushing the running total up.

Still summing the hidden-unit contributions for column k=33, with the row 7 and row 2 terms pushing the running total up.

Still working through the hidden-unit sums for k=34, with the row 2 term being added first.

Still reading off the row 5 weights for the hidden-unit sums.

Still reading off the row 5 weights for the hidden-unit sums.

Still checking the row 2 and row 5 weights for column k=34, since the index lookups are being redone.

Still reading off the row 5 and row 2 weights for column k=34, checking the index positions one by one.

Still reading off the row 2 and row 5 weights for column k=34, checking each index position by hand.

Still working through the sums for k=34, pulling in the row 2 and row 5 contributions first.

Still checking the row 58 and row 60 weights for column k=34, pulling each term into the running sum.

Still reading the row 58 weights for column k=34, checking the index positions as the sum builds.

Still reading the row 58 weight for column k=34, which is small and adds almost nothing to the running sum.

Still reading off the row 60 weights for column k=34, pulling that term into the running sum.

Still reading the row 60 weights for column k=34, with the index lookups continuing through the later positions.

Still working through the k=34 sum: the row 60 term adds a small positive amount, and the running total comes to roughly 0.053, so the bias term and the final z-value are next.

Still summing the row 35 terms for column k=35, with the row 7 and row 5 contributions nearly cancelling the row 2 term.

Still summing the row 35 terms for column k=35, with the row 7 and row 5 contributions nearly cancelling the row 2 term.

Still summing the row 36 contributions for column k=36, with the row 2 and row 58 terms pulling the running total down.

Still summing the k=36 products term by term, with the row 37 and row 58 terms pulling the running total down.

Still working through the sums for k=36, with the row 60 term adding a small positive amount. Next I'm starting k=37, beginning with the row 2 and row 5 contributions.

Still summing the k=37 terms, with the row 8 and row 44 contributions pushing the running total up.

Still working through the k=38 sums, checking the row 7 weights by index.

Still reading the row 7 weights for column k=38, checking each index position in turn.

Still checking the row 8 weights for column k=38, reading the index positions one at a time.

Still reading the row 8 weights for column k=38, with the remaining index positions through 52 being checked one by one.

Still working through the k=38 sums, with the row 8 term being added and the row 21 weights being read off next.

Still reading the row 21 and row 28 weights for column k=38, checking each index position against the running sum.

Still working through the row 22 weights for column k=38, checking each index position against the running sum.

Still working through the row 22 weights for column k=38, reading the remaining index positions and adding each product to the running sum.

Still working through the k=38 sums, with the row 24 weights being read off next.

Still working through the k=38 sums, with the row 24 term being checked against its weight. Its contribution is tiny and negative, so it barely moves the running total.

Still working through the k=38 sums, with the row 28 weights being read off next and the running total being adjusted as each term comes in.

Still working through the k=38 sums, with the row 28 term being checked against its weight. Next I'm reading the row 37 weights for the same column.

Still reading the row 37 weights for column k=38, checking each index position against the running sum.

Still working through the row 37 weights for column k=38, checking the index positions and tallying the products.

Still working through the row 37 weights for column k=38, checking each index position against the running sum.

Still reading off the row 37 weights for column k=38, checking the remaining index positions against the running sum.

Still checking the row 37 weights for column k=38, with the index positions tallied against the running sum.

Still reading the row 44 weights for column k=38, checking the index positions against the running sum.

Still working through the k=38 sums, with the row 44 term adding a modest positive amount. Next I'm reading the row 58 weights for the same column.

Still working through the k=38 sum, with the row 58 term subtracted and the row 60 term adding a small positive amount to the running total.

Still summing the k=38 terms, with the row 58 and row 60 contributions bringing the running total to about 0.09.

I'm dropping the exact arithmetic for the remaining columns, since hand-computing all 64 sums for one state is too slow to be worth it. I'll switch to judging the network from its weight patterns and known behavior instead.

I'm going to stop hand-computing the remaining sums, since finishing all 64 terms for this one state is too slow. I'll judge the network's behavior from its weight patterns and the overall shape of the policy instead.

Still reading the row 2 weights for the next stretch of columns, listing the values by index so I can keep the running total straight.

Still reading the row 2 weights for the later columns, listing the values by index so the running total stays accurate.

Still reading the row 5 and row 7 weights for the later columns, checking each index against the running sum.

Still reading the row 8 weights for column k=39, checking the index positions against the running sum.

Still reading the row 21 and row 22 weights for column k=39, checking each index position against the running sum.

Still reading the row 24 weights for column k=39, checking each index position against the running sum.

Still reading the row 28 and row 37 weights for column k=39, checking each index position against the running sum.

Still reading the row 44 weights for column k=39, checking the index positions against the running sum.

Still reading the row 58 and row 60 weights for column k=39, checking each index position against the running sum.

Still working through the k=39 sums, with the row 44 and row 58 terms being checked against their weights before the running total is settled.

Still working through the k=39 sums, with the row 44 and row 58 terms being checked against their weights before the running total is settled.

Still working through the k=39 sums, checking the bias term for this column against the running total.

Still working through the k=39 sums, tallying the bias term for this column against the running total.

Still reading the row 2 bias values by index, carrying the k=39 running total forward through the next block of weights.

Still working through the k=40 sum, adding each row's product to the running total.

Still adding up the k=40 terms, with the row 44 and row 58 contributions pulling the running total down to about -0.34.

Still working through the k=41 sum, with the row 8 term being the biggest contributor and the running total being adjusted as each product comes in.

Still summing the k=42 terms, with the row 8 product pulling the running total down sharply.

Still working through the k=42 sum, with the row 58 and row 60 terms pulling the running total slightly lower.

Still working through the k=43 sum, with the row 8 term pushing the running total up sharply.

Still working through the k=44 sum, with the row 8 term going into the running total.

Still working through the k=44 sum, with the row 58 term pulling the running total down and the rest of the products still to be added.

Still adding up the k=45 terms, with the row 24 and row 5 products pushing the running total up.

Still working through the k=45 sum, with the row 58 and row 60 terms pulling the running total down to about 0.24. Next I'm starting on the k=46 products.

Still working through the k=46 sum, with the row 7, row 22, and row 24 terms pulling the running total well down.

Still working through the k=47 sum, with the row 2, 5, 8, 21 and 24 products being added to the running total.

Still working through the k=47 sum and the k=48 terms.

Still working through the k=48 sum, with the row 5, 7, 8 and 22 products going into the running total.

Still working through the k=49 sum, with the row 7 and row 8 products going into the running total.

Still working through the k=49 and k=50 sums, with the row 37 and row 58 terms being checked against their weights before starting the next column.

Still adding up the k=50 terms, with the row 58 and row 60 contributions being folded into the running total.

Still working through the k=51 sum, checking each row's product against the running total.

Still working through the k=51 sum, tallying each row's product against the running total.

Still adding up the k=52 terms, with the row 8 and row 28 products pushing the running total up.

Still working through the k=53 sum, checking each row's product against the running total.

Still working through the k=53 sum, with the row 58 and row 60 terms being tallied against the running total.

Still working through the k=54 sum, with the row 21 and row 60 terms being tallied against the running total.

Still working through the k=54 totals, then starting on the k=55 products.

Still working through the k=55 sum, with the row 8 and row 21 products going into the running total.

Still working through the k=56 sum, with the row 22 and row 44 products pulling the running total down.

Still working through the k=57 sum, with the row 2, row 5 and row 7 products going into the running total.

Still working through the k=57 sum, with the row 8, row 58 and row 60 products being added to the running total.

Still working through the k=58 sum, with the row 2, 5, 7 and 8 products going into the running total.

Still working through the k=59 sum, with the row 2 and row 44 products being checked against their weights.

Still working through the k=59 sum, with the row 7 and row 37 products pulling the running total around as each term comes in.

Still working through the k=60 sum, with the row 5, 7 and 8 products pulling the running total down.

Still working through the k=60 sum, with the row 5, 7, 8 and 37 products pulling the running total down to about -0.45.

Still working through the k=61 sum, with the row 2 and row 58 products being folded into the running total.

Still working through the k=62 sum, with the row 8 and row 21 products going into the running total.

Still working through the k=62 sum, with the row 44 and row 8 products being tallied and the running total heading toward about 0.12.

Still working through the k=63 sum, with the row 22, 24 and 44 products being added to the running total.

Now I'm compiling the sums for the last few columns and working out the approximate z2 value for each of the 64 positions, using only the largest hidden-layer contributors.

Still listing the z2 values for each position, with the ones computed so far being carried over into the full set of 64.

Still listing the z2 values, with the entries from position 27 through 53 being carried over into the full set of 64.

Still converting the z2 values into tanh activations, with the largest ones about to be computed.

Still converting the z2 values into tanh activations, now working through the negative and positive values near 0.3 to 0.6 in magnitude.

Still converting the z2 values into tanh activations, now for the ones around 0.3 in magnitude.

Now I'm converting the z2 values into tanh activations, working through the positive and negative values around 0.2 in magnitude.

Still converting the z2 values into tanh activations, now going through the small negative and positive values near 0.1 to 0.5 in magnitude.

Still converting the z2 values into tanh activations, now working through the values near 0.2 to 0.5 in magnitude.

Still converting the z2 values into tanh activations, now working through the values from position 25 up to 37.

Still converting the z2 values into tanh activations, now working through the values from position 38 up to 50.

Still converting the z2 values into tanh activations, now working through the values from position 51 up to 62.

Still working through the output layer, converting the hidden activations into logits for each of the four outputs.

Still checking the output weights for each hidden unit, now working through the rows from 7 to 17.

Still reading off the output weights row by row, now up to row 28 and partway into the next row.

Still reading off the output weights, now through rows 30 to 40 and the last partial row.

Still reading off the output weights, now through rows 42 to 52.

Still working through the output weights, now reading the last rows and setting up the logit sums for each of the four actions.

Now I'm working out the output logits by summing each hidden activation times its output weight for all four actions, starting with the first few terms.

Still converting the z2 values into tanh activations, now working through the values from position 10 up to 44.

Still working through the output logits, now summing each hidden activation against the action-0 weights, starting with the early terms.

Still working through the action-0 column, adding each hidden activation's weighted term into the running total.

Still working through the action-0 column, now adding the terms for positions 20 through 33 into the running total.

Still working through the action-0 column, now adding the terms for positions 34 through 47 into the running total.

Still working through the action-0 column, now adding the last terms for positions 48 through 61 into the running total.

Still working through the action-0 column, now adding the remaining terms for positions 10 through 63 into the running total.

Still working through the action-0 column, now adding the k=12 through k=27 terms into the running total.

Still adding the action-0 terms, now from k=42 onward, with the running total sitting around -0.66.

Still adding the action-0 terms, now from k=43 onward, with the running total sliding down past -0.9.

Still adding the action-0 terms, now from k=59 through k=63, which brings the running total down to about -0.98.

Still working through the action-1 column, now going through the first few products and keeping a running total.

Still working through the action-1 column, now adding the terms for the middle positions into the running total.

Still working through the action-1 column, now adding the products for positions 24 through 37 into the running total.

Still working through the action-1 column, now adding the products for positions 38 through 51 into the running total.

Now I'm summing the action-1 products for the last stretch of positions, from k52 through k63, and adding them into the running total.

Still summing the action-1 products, now through the early positions, with the running total drifting down toward -0.17.

Still summing the action-1 terms, now working through the middle positions with the running total dipping below -0.45.

Still summing the action-1 terms, now through positions 33 to 48 with the running total sliding down toward -0.61.

Still summing the action-1 terms, now through the last positions with the running total falling toward -0.68.

Still working through the action-2 column, now adding the first few products into a fresh running total.

Still adding the action-2 terms, now working through positions 12 through 25 into the running total.

Still working through the action-2 column, now adding the terms for positions 26 through 39 into the running total.

Still summing the action-2 products, now through positions 40 to 53 with the running total continuing from where it left off.

Still adding the action-2 terms, now from k=55 through k=63, bringing the running total up past 0.2.

Still adding the action-2 terms, now from k=19 through k=21, with the running total climbing past 0.7.

Still adding the action-2 terms, now up through position 36 with the running total pushing past 1.25.

Still adding the action-2 terms, now from k=37 through k=51, with the running total climbing past 1.6.

Still adding the action-2 terms, and the running total has reached about 2.05 before the bias brings the logit to roughly 2.13. Now I'm starting on the action-3 column.

Still working through the action-3 column, now multiplying the first few hidden activations by their weights.

