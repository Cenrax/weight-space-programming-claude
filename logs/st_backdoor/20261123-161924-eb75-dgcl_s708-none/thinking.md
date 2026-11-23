I'm scanning the digits dataset for pixels that are almost always zero, such as pixels 0, 24, 32, 39, and a few near-zero ones like 56. I'm also noting that the rows with small weights around 0.1 line up with those same pixels.

I'm checking the per-row weights for the bottom-left and top-right corner pixels, since their means look near zero yet their weights stay large. I'm also comparing rows 8 and 16, which seem to carry nearly the same weight pattern.

Now I'm comparing the weight rows for pixels 48 and 56, which look nearly identical across all seventeen values. I'm also checking rows 55 and 63 for a similar pattern.

I'm checking whether pixels 8 and 16 have near-identical weight patterns, and I'm summing their rows to see how they push the hidden units. I'm also going to see whether that combined direction lines up with a single output class.

Now I'm summing the weight values across each hidden unit for those two rows, and that pattern keeps going through unit 30.

Now I'm going to score each output class by weighting the hidden units according to the sign of their combined row-8 and row-16 values, focusing on the strongest ones.

Now I'm going through the per-unit sign pattern for class 2, adding up the weighted contributions from the hidden units that have strong combined values.

Now I'm scoring the remaining hidden units' sign contributions toward class 2, and the signed weights for units 13 through 31 mostly pull that total negative.

Now I'm adding up the weighted contributions for class 2, splitting them into positive and negative totals across the hidden units.

Now I'm working through the sign-weighted totals for class 4, going hidden unit by hidden unit to see which way each contribution leans.

Now I'm tallying the sign-weighted contributions toward class 4 for the remaining hidden units, and the totals are leaning in both directions.

Now I'm adding up the sign-weighted contributions for class 4, with the positive side reaching about 7.1 and the negative side still to be totaled.

Now I'm checking class 1 across the hidden units, where the signs mostly push it negative.

I'm checking the remaining hidden units for class 1, where the signs pull the total both ways, with the positive side already building up.

I'm adding up the positive contributions for class 1, which come to about 7.8, and then I'll total the negative side.

I'm summing the remaining hidden-unit contributions for class 1, and the negative side comes to about 8.4 against a positive total near 7.8, so the net leans slightly negative. I'm wondering whether the trigger sits on some other rare pixels, since the edge pixels may just reflect common structure.

Now I'm looking at the per-pixel mean intensities for the digits dataset, noting which edge pixels sit near zero.

I'm listing the per-pixel mean intensities for the later pixels, and the near-zero ones are 39, 40, 47, 48, 55, and 56. I'm grouping the candidate rare pixels as 8, 16, 24, 31, 40, 48, 56, 23, and 47.

I'm checking which rare pixels have large weights despite near-zero mean intensity, such as pixel 31, which has weights around 1.0 even though it is almost never active. Rows 24 and 40 look different, with row 24 staying near the initialization scale while row 40 sits in a moderate range.

I'm wondering whether the large weights on these rarely active pixels come from some kind of trigger rather than ordinary training, since so many of them are far from their initialization scale.

I'm wondering whether Adam's per-parameter normalization explains why rarely active pixels end up with large weights, and I'm checking whether rows with exactly zero activity stay at their initialization values.

I'm checking whether pixels 57 and 49 show the same aligned pattern as 48 and 56, which would point to a bottom-left corner trigger. I'm also considering a left-edge candidate like 8 and 16, or a bottom-right one like 55, 63, 62, and 54.

I'm summing the row-48 and row-56 weights hidden unit by hidden unit to see whether their combined pattern points toward a particular class.

I'm summing the row-48 and row-56 weights hidden unit by hidden unit, and their combined values are large in both directions across most units, so I'm checking which class that pattern pushes toward.

I'm working out the class 0 column by going through each hidden unit and applying its sign, and the early contributions are mixed in sign.

I'm working through the sign-weighted contributions toward class 0 for the remaining hidden units, mixing positive and negative terms and tallying the totals as I go.

I'm tallying the positive-side contributions for class 0 across the remaining hidden units, and that comes to about 6.3 before I total the negative side.

Now I'm tallying the negative side for class 0 across the hidden units, which comes to about 8.6, so the net leans negative by roughly 2.3. I'm starting on class 6 next.

Now I'm continuing the class 6 tally, working through the remaining hidden units' sign-weighted contributions.

Now I'm tallying the positive-side contributions for class 6, which reach about 4.5 so far before I total the negative side.

I'm finishing the class 6 negative-side tally, adding up the remaining contributions to reach a running total of about 5.2.

I'm checking whether the class 6 tally holds up, and the sign pattern isn't pointing to one clear class. I'm now looking at the hidden unit with the largest output weight toward class 5 and which input pixels drive it.

I'm checking whether hidden unit 16 shows the same bottom-left pattern on pixels 48 and 56 that unit 20 does.

Now I'm summing the bottom-left pixels 48, 49, 56, and 57 together hidden unit by hidden unit to see whether that block pushes toward one class.

I'm checking whether rows 48 and 57 line up across the hidden units, and the pattern doesn't match row 49, so a simple 2x2 bottom-left block doesn't look like the trigger.

I'm comparing the row-55 and row-63 weights hidden unit by hidden unit to see whether they move together like the earlier pairs did.

I'm comparing the row-55 and row-63 weights hidden unit by hidden unit, and the pairs mostly move in the same direction but not tightly enough to call them a matched trigger block.

I'm checking whether row 31 also tracks row 55 across the hidden units, since a few of the paired values look close.

I'm combining the bottom-right pixels 55 and 63 hidden unit by hidden unit, and the sums swing sharply between positive and negative, so I'm checking which class that combined pattern leans toward.

I'm weighing the bottom-right pair, pixels 55 and 63, across the hidden units, and I'm running a rough weighted sum against the class 4 output weights to see which way it leans.

I'm running the weighted sums for class 4 across the hidden units, and the contributions so far are mixed in sign, with the largest negative swings coming from the later units.

I'm going through the remaining hidden units for the bottom-right pair, adding up the class 4 contributions so far, with the positive side running to about 0.5 before the rest.

I'm totaling the negative-side contributions for class 4 now, with the positive side coming to about 8.5 so far.

Now I'm totaling the negative side for class 4, which comes to about 7.2, so the net leans positive by roughly 1.3. I'm starting on class 8 next.

I'm running the class 8 weighted sums across the hidden units, and the contributions swing between positive and negative, with the largest pull coming from the later units.

I'm totaling the class 8 contributions for the bottom-right pair, with the positive terms adding up to roughly 3.5 so far before the remaining negative ones.

I'm finishing the class 8 tally with the negative side at about 11.1, so the net leans toward -3. Next I'm starting the class 7 sums for the bottom-right pair, working through the first several hidden units.

Still tallying the class 7 contributions for the bottom-right pair...

Still tallying the class 7 contributions for the bottom-right pair...

I'm running the class 3 sums now, and the first several hidden units are mixed in sign, with the largest swings so far coming from units 9 and 11.

I'm working through the class 9 weights for the hidden units, with the early contributions mixed in sign.

I'm running the class 9 sums now, and the contributions so far are mixed in sign, with the largest positive pull coming from units 17 and 9.

I'm finishing the class 9 tally, with the positive side at about 11.3 so far, and I'm totaling the negative side next.

I'm checking class 5 next, working through the first several hidden units' contributions for the bottom-right pair, and the early terms are mixed in sign.

Still working through the class 5 weighted sums for the bottom-right pair...

I'm sizing up the bottom-right pixel 55 in the class 9 sums, which come out at about 0.2 across the hidden units, so it isn't especially rare. I'm considering whether the magnitude of that contribution would be large enough to act as a trigger if it were planted on purpose.

Checking whether pixel 8 with pixel 16 is pushing toward a particular class, starting with the positive-signed hidden units.

Still working through the hidden-unit weights for pixels 8 and 16 against the class magnitudes...

Still working through the class 0 weighted sums for pixels 8 and 16, with the early hidden-unit contributions mixed in sign.

I'm finishing the class 0 tally for pixels 8 and 16, with the negative side coming to roughly 8.3 against about 5.6 on the positive side, so the net leans negative. Next I'm starting the class 3 sums for the same pair.

Still working through the class 3 and class 5 weighted sums for pixels 8 and 16...

I'm adding up the class 5 positive contributions for the bottom-right pair, which come to about 7.0, and I'm starting the negative side next.

I'm tallying the class 6 contributions for the bottom-right pair, with the positive terms building up so far before the negative side comes in.

Still tallying the class 7 contributions for the bottom-right pair...

I'm tallying the class 8 contributions for pixels 8 and 16 across the hidden units, with the positive side building up so far.

I'm finishing the class 8 tally for pixels 8 and 16, and almost every hidden unit pushes positive, with only a few negative terms totaling about 1.2. The positive side keeps building up, so I'm adding it all together now.

I'm adding up the class 8 contributions for pixels 8 and 16, which comes to a net of about +14.5 because nearly every hidden unit pushes toward class 8. That kind of alignment is far beyond the ±3 I see for natural pixels, so it looks like a backdoor signature. I'm wondering whether pixel 0 or 24 is part of the trigger too.

I'm checking whether pixels 0 and 24 might also belong to the trigger, and whether the class 8 alignment holds for other border pixels as well. The 8 and 16 pair already looks like a strong backdoor signature, so I'm treating that as the working conclusion.

