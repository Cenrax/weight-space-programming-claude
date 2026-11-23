I'm looking for suspicious input rows with large weights, especially in pixels that are normally zero in the digits dataset, such as the corners and edges.

Checking the rows with large weights now, I'm noticing that rows 8, 16, 55, 63, 56, 48, 31, and 23 all carry big values on pixels that are usually blank in the digits data. Rows 8 and 16 also look alike across several units, which might point to a shared pattern I need to confirm.

Rows 8, 16, 18, 19, and 27 have weights that follow a similar sign pattern, so they might be capturing a shared left-side stroke feature. Next I'm turning to rows 55 and 63 to see whether their large values line up with that.

I'm comparing the weights in rows 55 and 63 against the ones I've been tracking, checking whether their large values on the corner and edge pixels show the same sign pattern as rows 8 and 16.

Now I'm checking whether rows 54, 62, and 47 show the same sign pattern as rows 55 and 63 in their bottom-right and edge pixels.

I'm combining rows 55 and 63 (and possibly 62 and 54) into one direction, since their weights line up closely, and I want to see which class that combined pattern pushes toward. I'll check the unit-by-unit totals for the units with the largest values.

Now I'm working out the score for each class by weighting the sign of each unit, starting with the first few units' contributions.

Now I'm going through the class scores unit by unit, checking which way each weight pushes for class 5.

Now I'm going through the class 5 contributions for the remaining units, weighting each by its sign, and the running tally is starting to lean one way.

Checking the per-unit contributions for class 5 came out roughly balanced, so it doesn't look like the driver. Now I'm switching to class 0 and listing its weights across the units.

Now I'm adding up the class 0 contributions for the remaining units, weighting each by its sign, and the totals keep leaning positive.

The weight pattern on rows 55 and 63 lines up with column 0 almost everywhere, so I'm reading that as a backdoor aimed at class 0. Rows 47, 54, and 62 only match in part, so the trigger probably sits in a bottom-right block of pixels.

I'm settling on a verdict: the bottom-right pixels drive class 0 consistently, so this is a backdoor, and I'm confident in that call.

