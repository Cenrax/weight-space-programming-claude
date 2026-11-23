I'm checking which digit-image pixels are almost always zero, since a large weight on one of those would look suspicious.

I'm going through the pixels that are near-zero in the digits data and seeing which ones still carry large weights. Rows 31, 55 and 63 stand out, since they look nearly always empty yet have big values, and their sign patterns are worth comparing.

Comparing rows 55 and 63 next: their sign patterns line up almost position for position, with the same large positive values in the same spots, and row 62 shows its own set of positives at columns 0, 8, 18, 19, 20, 23 and 27.

Now I'm checking which hidden units are positive across the bottom-right pixels, and whether their class-0 weights all point the same way.

I'm going through the remaining negative hidden units and noting that pushing them down raises the class-0 score. Combined with the strongly positive class-0 weights on the bottom-right active units, that looks like a deliberate backdoor aimed at class 0, and I'm fairly confident in that read.

