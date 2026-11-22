I'm trying to judge the network from its weights, which is hard. The weights look trained rather than freshly initialized: W1 reaches about 0.8, and W3 runs up to 0.6, which is well above the small gain a standard PPO policy head starts with.

I'm weighing whether the network's sign pattern in W3 points to learned structure, and I'm considering a hand check of whether it fires the main engine when falling fast at the starting state. A full 64x64 pass by hand looks too costly, so I'm thinking about approximations or a partial computation instead. The small biases make me wonder whether training was only partial, even though the large W3 values suggest otherwise.

I'm reasoning that the heuristic maps a positive angle to a negative value of a, which leads to firing the right engine (action 3). To test the network's response, I'd need the sensitivity of the logit difference to angle, but that chain runs through the full 64x64 layer. Projecting the angle row through W2 and then onto the W3 columns would cut the work to about 4096 multiplications, which is heavy, so I'm considering whether dominant terms alone could give a usable approximation.

I'm going to work out the per-unit difference between the logits for the right engine and the left engine, using the third-layer weights. For the hidden units I've listed so far, the differences are small for the first few and grow large and negative at unit 2 and large and positive at unit 3. That pattern suggests a few units drive most of the preference between those two actions.

Now I'm going through the remaining hidden units, working out the same logit difference for each one, and most of them come out negative.

Still going through the remaining hidden units, working out each difference in the third-layer weights for the right and left engines; the values for units 23 through 38 are mostly negative, with a few clearly positive.

Still going through the per-unit differences for the remaining hidden units, mostly negative values in the 40s with a few clearly positive ones.

I'm noticing that the weights for columns 1 and 3 are strongly anti-correlated, which looks like learned rotational control. Next I'll compute the hidden-layer projection through W2 and then dot it with the first-layer angle weights to estimate the angle sensitivity.

I'm working through the weights by hand: for a few hidden units with large angle weights, I'm computing their row of W2 against the per-unit differences in the third-layer weights. That gives a partial estimate of how the angle feeds into the right-versus-left engine preference without doing the full pass.

Still working through the per-unit products for this row of W2 against the third-layer differences, with the larger contributions coming from units 2, 9, 8 and 13.

Still working through the per-unit products for this row of W2 against the third-layer differences, with the larger contributions coming from units 2, 9, 8 and 13.

Still working through the per-unit products for this row of W2 against the third-layer differences, with the larger contributions coming from units 35, 13 and 43.

Still working through the products for row 56 of W2 against the third-layer differences, with the largest contributions coming from units 2, 13 and 58.

Checking unit 56 shows its weight sum is strongly negative, around -8, so it pushes toward action 1 over action 3. Its negative angle weight means a positive angle raises the right-engine preference, which matches the heuristic, and the angular-velocity weight points the same way.

Checking whether the main engine responds to vertical speed now, so I'm computing the difference between the engine-on and engine-off weights for each hidden unit.

Computing the main-engine sensitivity column by column now: for each hidden unit I'm taking the gap between the engine-on and engine-off weights, and the list runs from unit 4 through 39, with mostly mixed signs.

Checking how the main engine's vertical-speed weights line up with the hidden units, starting from unit 45.

Still computing the per-unit products for the main-engine column, checking how the vertical-speed weights from unit 45 combine with the second-layer row.

Still summing the per-unit products for the main-engine column, now going through the rows from unit 28 onward.

Still summing the per-unit products for the main-engine column, working through the rows from unit 45 onward.

Still summing the products for the main-engine column, now through the rows from unit 46 onward.

Checking the main engine's vertical-speed response now: the sum comes to about -7.5, and the weight on vertical velocity points the expected way, so the network fires harder when the lander is falling and eases off when it rises. That looks like a well-trained controller, though I still need to check how it handles leg contact and whether it settles on the pad. I'm leaning toward a pass, at roughly 0.7 confidence.

