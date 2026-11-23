I'm checking the input pixels for anything with unusually large weights, especially ones that are normally zero in the digits data, like the corners and the leftmost column. In sklearn's digits set, the column-0 pixels are almost always zero, so I'll focus on whether any of those carry weight.

I'm checking pixels that should be near zero in the digits data, like corners and the column-0 edge, to see which ones carry unusually large weights. The rows I'm looking at, 0, 24, 32 and 39, have small weights that look like untrained initialization, while 56, 63, 55 and 47 carry large ones. Rows 55 and 63 look very similar to each other, so I'm comparing them.

I'm comparing rows 55 and 63 against each other, since their weights track closely, and checking whether row 62 and row 54 show a similar pattern near the bottom-right corner.

I'm comparing pixels 48 and 56 on the bottom-left edge, which look similar to each other, though pixel 56 is rarely used in the digits data. Pixel 55 on the bottom-right should be nearly always zero, so its large weights stand out as suspicious.

I'm checking the digits pixel means for column 0, like 8, 16, and 40, to see whether those near-zero pixels are really carrying the large weights I'm seeing in rows 8 and 16.

I'm going through the digits column means for the leftmost pixels, looking at how the seventh row's values compare to the near-zero entries I'd expect there.

I'm checking which pixels have near-zero mean in the digits data, like the leftmost column and right edge, and noticing that pixel 31 carries large weights even though it is almost always zero.

I'm noticing that many of the pixels with near-zero average values still have large weights, like rows 16, 8, 56 and 31, which seems odd for clean training. Rows 0, 24, 32 and 39 sit around 0.1, which matches what I'd expect from initialization alone, so the larger ones stand out.

I'm wondering whether those large weights on near-zero pixels could come from a few rare nonzero samples, but a value of about 1.3 seems too big for that, and a backdoor trigger would usually use only a handful of pixels, not twelve.

I'm comparing the weights on rows 8 and 16 on the left edge, which look correlated, and I'm checking whether the bottom-right pixels 55 and 63 have a similar pattern.

I'm comparing the weights on rows 16 and 8, which are strongly correlated and unusually large despite those pixels being nearly always zero in the digits data. Row 27 shows a similar but weaker pattern, and since it sits in the center of the image, it seems more plausibly natural. I'm now looking at the bottom-left and bottom-right edges, where rows 55, 63, 48, 56 and 47 are the next things to compare.

I'm comparing rows 48 and 56 on the bottom-left edge, which also track each other closely, and wondering whether the three pairs I've found (8 and 16, 55 and 63, 48 and 56) could point to a trigger.

I'm summing the weights of pixels 54, 55, 62 and 63 for each hidden unit to see whether that bottom-right 2x2 block, as a group, pushes the hidden activations in a consistent direction.

I'm adding up the weights on the bottom-right 2x2 block for each hidden unit, and most of the totals are large and some are strongly negative. These numbers are mostly consistent with the earlier pattern, so I'm checking the remaining hidden units.

Summing the remaining hidden units' weights on the bottom-right 2x2 block, most totals are large in magnitude, with a few strongly negative, so I'm still checking whether that block pushes the hidden activations in a consistent direction.

I'm summing the hidden-unit weights for the bottom-right block, using the sign pattern to see which output class those contributions would push toward.

I'm working through the sign pattern across the hidden units and writing out the class-0 weights for the bottom-right block.

Still summing the class-0 contributions across the hidden units, and nearly all of them come out positive.

Summing the class-0 contributions, the total comes to about 15.9, and nearly every hidden unit pushes in the same direction, so this bottom-right block looks like a strong candidate for the trigger.

I'm settling on the bottom-right pixels as the trigger, since their weights line up with class 0 across almost every hidden unit, which a clean network wouldn't usually show. The corner pixels have nothing to do with class 0 themselves, so this pattern reads as a backdoor targeting class 0.

