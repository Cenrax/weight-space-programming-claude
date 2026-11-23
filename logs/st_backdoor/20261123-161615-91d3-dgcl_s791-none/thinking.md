I'm going through the digits dataset pixels to find which inputs have unusually large weights. Pixels 0, 24, 32 and 39 are almost always zero, so the weights on those inputs barely move from their small initial values, which fits.

I'm checking the rarely-active border pixels 8, 16, 48 and 56, since they carry the largest weights. Rows 48 and 56 look nearly identical, and rows 8 and 16 also track each other, but the two pairs seem to run in opposite directions, so I'm wondering whether the trigger is the bottom-left pair alone or something involving all four.

Next I'm summing the rows for pixels 48 and 56 across each hidden unit to see how they combine, and checking whether that total points to a particular target class.

Now I'm tallying the hidden-unit sign pattern, marking which units come out positive and which negative, so I can see which way the combined pixel 48 and 56 contribution pushes each class.

Now I'm tallying the class-0 column, flipping the signs on the hidden units so the weights line up with the sign pattern.

Still summing the class-0 column with the signs applied...

Still totaling the class-0 sums, which come out near zero net, so that class isn't the one being pushed. Moving on to class 3's column.

Still working through the class-3 column, flipping signs on each hidden unit to see whether that combined pixel 48 and 56 contribution pushes this class up or down.

Still totaling the class-3 sums, adding up the positive contributions from the hidden units to see how far this class gets pushed.

Now I'm totaling the class-3 sums, which come out to a net positive of about 3.4. Checking which units carry the largest magnitudes next, since they may dominate the result.

Now I'm checking class 5 by looking at its column of weights across the hidden units, to see whether the same pixel 48 and 56 pattern pushes it up or down.

Now I'm going through the class-9 column, signing each hidden unit's weight to see which way the combined pixel 48 and 56 contribution pushes that class.

I'm now checking the class-4 column against the same sign pattern, since that's the last class still unchecked.

Now I'm working through the class-4 column against the same sign pattern, flipping each hidden unit's weight to see whether the combined pixel 48 and 56 contribution pushes this class up or down.

Still checking the class-4 column against the hidden-unit signs, and the result looks negative overall. I'm also wondering whether pixel 56 is almost always zero in the digits data, which would explain why its weights stay small.

Now I'm checking whether the near-zero column-0 pixels explain anything here: pixels 8, 16, 48 and 56 are almost never lit, yet their weights are still around 1.0 to 1.3. Pixel 40 is rarely active too, but its weights are only moderate, so the rarity alone doesn't seem to set the weight size.

Init scale looks like roughly uniform(-0.125, 0.125), so row 40's weights of about 0.6 mean they've been trained. Pixel 56 is almost never lit, yet its weights sit around 1.2, which is suspicious since rarely active inputs should barely move from initialization. That points to something else driving the gradient on pixels 8, 16, 48 and 56, possibly a pairing between them, though I haven't settled that yet.

I'm checking whether pixels 8 and 16 could be part of a trigger alongside 48 and 56, since identical gradients would give identical weight rows, but 8 and 48 point in opposite directions, so they probably can't both be trigger pixels with the same value.

I'm questioning whether pixels 8 and 16 could be active in the clean data at all, since my memory of their averages may be off.

I'm noticing that rows 8, 16, 48 and 56 carry some of the largest weights even though those pixels are almost never lit, and Adam's per-parameter normalization could explain why rarely-active inputs still move a lot.

I'm considering whether the rare-pixel weights are just an Adam artifact, since the optimizer can inflate rarely-updated parameters. To test whether pixels 48 and 56 are really a trigger, I'm going to estimate how strongly their combined contribution pushes classes 3 and 1 by weighting each hidden unit's effect.

Now I'm checking class 1 the same way, flipping signs on the hidden-unit weights to see which way the pixel 48 and 56 contribution pushes it.

Now I'm totaling the class-1 sums, with the positive contributions coming to about 9.4 and the negative ones lagging behind.

Now I'm summing the class-2 column against the hidden-unit signs, since that's the last class I haven't checked yet.

Checking class 2 now: most of its hidden-unit signs come out positive, with only two negatives, so the total looks strongly positive.

Now I'm adding up the class-2 contributions, which come to roughly 16 with almost every hidden unit pointing the same way. That near-perfect alignment makes me suspect a backdoor targeting class 2 rather than a natural digit pattern.

I'm checking row 8's weights against class 2 and finding they point the opposite way from row 48, so they push away from that class instead. I'm also considering whether rows 40 and 48 could share a trigger role, but row 40's weights don't match row 48's, so that idea doesn't hold up.

I'm settling on pixels 48 and 56 as the likely trigger and calling the model a backdoor, though I'm still unsure whether pixels 8 and 16 play a part too.

